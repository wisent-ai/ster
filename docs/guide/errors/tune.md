# How training, scoring and rewriting adapters fail

Every declared way a `ster tune` command, `ster vector evaluate --strengths`
and `ster vector ablate` fail, with their `ster request` twins: the settings
every trainer and each objective takes, the example sets, what every run
shares once its model is loaded, its checkpoints and resuming from them, the
ranks a run is shared by and training every base weight, the
reward policy optimization scores with and the conversations it samples,
choosing a steering strength, and fitting a trained artifact to the
checkpoint a merge, an export or an ablation writes. The adapter artifact
itself is on [lora.md](lora.md), loading the model on
[model.md](model.md), and encoding text on [runtime.md](runtime.md). How a
refusal reads and which status it exits with is on
[How Ster fails](../errors.md).

Everything below the marker is
`ster errors list --markdown --page docs/guide/errors/tune.md`;
`tests/errors/catalogue.sh` refuses a page that
differs from it.

<!-- generated: ster errors list --markdown -->
## `ster.tune.settings`

check the passes, accumulation, batch, learning rate, sequence limit, gradient norm, AdamW settings and held-out scoring a training run is given, before any model, data or checkpoint is read

Started through: run only by the functionalities that use it. Uses: none. Failure catalogue `ster.tune.settings`: 12 declared cause(s) of its own.

<a id="ster-tune-settings-passes-none"></a>

### `ster.tune.settings.passes-none`

- **What failed:** starting {subject}
- **Cause:** {subject} requires at least one {pass}
- **Observed state shown:** --{pass}s 0
- **Fix:** give --{pass}s a count of at least 1
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/scales/settings.sh::no_pass_is_refused_before_the_model_loads`

<a id="ster-tune-settings-accumulation-none"></a>

### `ster.tune.settings.accumulation-none`

- **What failed:** starting {subject}
- **Cause:** {subject} requires an accumulation of at least one {unit}
- **Observed state shown:** --accumulation {value}
- **Fix:** give --accumulation a count of at least 1; 1 steps the optimizer after every forward pass
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/scales/settings.sh::no_accumulation_is_refused_before_the_model_loads`

<a id="ster-tune-settings-batch-none"></a>

### `ster.tune.settings.batch-none`

- **What failed:** starting {subject}
- **Cause:** {subject} requires a batch of at least one {unit}
- **Observed state shown:** --batch-size {value}
- **Fix:** give --batch-size a count of at least 1; 1 reproduces an unbatched run byte for byte
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/scales/settings.sh::no_batch_is_refused_before_the_model_loads`

<a id="ster-tune-settings-learning-rate-unusable"></a>

### `ster.tune.settings.learning-rate-unusable`

- **What failed:** starting {subject}
- **Cause:** {subject} requires a finite learning rate above zero
- **Observed state shown:** --learning-rate {value}
- **Fix:** give --learning-rate a finite number above zero, such as 0.0001
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/scales/settings.sh::an_unusable_learning_rate_is_refused_before_the_model_loads`

<a id="ster-tune-settings-sequence-short"></a>

### `ster.tune.settings.sequence-short`

- **What failed:** starting {subject}
- **Cause:** max_sequence must be at least two tokens, so that one token can predict another
- **Observed state shown:** --max-sequence {value}
- **Fix:** give --max-sequence at least 2, as many tokens as the longest {unit} the run should train on
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/scales/settings.sh::a_sequence_limit_below_two_is_refused_before_the_model_loads`

<a id="ster-tune-settings-grad-norm-unusable"></a>

### `ster.tune.settings.grad-norm-unusable`

- **What failed:** starting {subject}
- **Cause:** {subject} clips each step's whole gradient to --max-grad-norm, which must be a finite number above zero: at zero or below every step would be erased, and a norm that is not a number clips nothing
- **Observed state shown:** --max-grad-norm {value}
- **Fix:** give --max-grad-norm a finite number above zero, the largest L2 norm one step's whole gradient may keep, or leave it out to step every gradient unclipped
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/scales/settings.sh::an_unusable_gradient_norm_is_refused_before_the_model_loads`

<a id="ster-tune-settings-optimizer-setting"></a>

### `ster.tune.settings.optimizer-setting`

- **What failed:** starting the optimizer of {subject}
- **Cause:** --{flag} {value} is not {bound}, and AdamW takes no other
- **Observed state shown:** --{flag} {value}
- **Fix:** give --{flag} {example}
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/scales/settings.sh::an_optimizer_setting_out_of_range_is_refused`

<a id="ster-tune-settings-validation-unpaired"></a>

### `ster.tune.settings.validation-unpaired`

- **What failed:** scoring a held-out set during the run
- **Cause:** the held-out set {set} names is scored every --eval-every steps, so {given} needs {missing}; Ster assumes neither
- **Observed state shown:** {given} given without {missing}
- **Fix:** give both {set} and --eval-every, or neither and no --keep best
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/scales/settings.sh::validation_without_its_pair_is_refused`

<a id="ster-tune-settings-keep-unknown"></a>

### `ster.tune.settings.keep-unknown`

- **What failed:** reading which weights the run writes
- **Cause:** --keep {value} is neither last, the weights of the last step, nor best, those of the lowest held-out loss
- **Observed state shown:** --keep {value}
- **Fix:** give --keep last or --keep best
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/scales/settings.sh::an_unknown_keep_is_refused`

<a id="ster-tune-settings-pack-narrow"></a>

### `ster.tune.settings.pack-narrow`

- **What failed:** packing the examples into rows of {pack} tokens
- **Cause:** an example may be as long as --max-sequence {max} tokens, and a row of {pack} could not hold it
- **Observed state shown:** --pack {pack}; --max-sequence {max}
- **Fix:** give --pack at least {max}, or leave it out to read one example a row
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/scales/packing.sh::a_pack_narrower_than_an_example_is_refused`

<a id="ster-tune-settings-pack-unfit"></a>

### `ster.tune.settings.pack-unfit`

- **What failed:** packing the examples of a run on {model}
- **Cause:** {why}, so an example packed beside others would not read what it reads alone
- **Observed state shown:** --pack {pack} on {model}
- **Fix:** leave --pack out on this model, so each example reads one row of its own
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/scales/packing.sh::a_model_that_cannot_pack_is_refused`

<a id="ster-tune-settings-pack-images"></a>

### `ster.tune.settings.pack-images`

- **What failed:** packing the examples of the set {set}
- **Cause:** example {index} shows images, whose features fill the image tokens of a row of its own
- **Observed state shown:** --pack {pack}; example {index}: {count} images
- **Fix:** leave --pack out for examples with images
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/scales/packing.sh::examples_with_images_are_not_packed`

## `ster.tune.objective`

check the settings only one objective takes: the preference loss (dpo, ipo, kto, orpo, simpo), its beta and the settings each loss reads, the prompts length-normalized losses and reward modeling need, the strength and layer of BiPO's vector, and the group, turns, rollout batch, simulated user or environment, beta, temperature, nucleus and token budget of policy optimization

Started through: run only by the functionalities that use it. Uses: none. Failure catalogue `ster.tune.objective`: 19 declared cause(s) of its own.

<a id="ster-tune-objective-loss-unknown"></a>

### `ster.tune.objective.loss-unknown`

- **What failed:** reading the preference loss
- **Cause:** unknown preference loss {value}; expected dpo, ipo, kto, orpo or simpo
- **Observed state shown:** --loss {value}
- **Fix:** give --loss dpo for the sigmoid loss of DPO, ipo for IPO's squared loss, kto for KTO's prospect loss, orpo for ORPO's odds ratio beside the chosen side's likelihood, or simpo for SimPO's reference-free margin
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/runs/objectives.sh::an_unknown_preference_loss_is_refused`

<a id="ster-tune-objective-beta-unusable"></a>

### `ster.tune.objective.beta-unusable`

- **What failed:** starting {subject}
- **Cause:** {subject} requires a finite beta above zero; at zero every pair's loss is the constant log 2 and no gradient reaches the model
- **Observed state shown:** --beta {value}
- **Fix:** give --beta a finite number above zero; 0.1 is the value the DPO paper reports across its settings
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/runs/objectives.sh::a_beta_of_zero_is_refused_before_the_model_loads`

<a id="ster-tune-objective-strength-unusable"></a>

### `ster.tune.objective.strength-unusable`

- **What failed:** starting bi-directional preference optimization
- **Cause:** bi-directional preference optimization requires a finite strength above zero, the scale +v and -v are added at
- **Observed state shown:** --strength {value}
- **Fix:** give --strength a finite number above zero, such as 1
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/runs/objectives.sh::a_strength_of_zero_is_refused_before_the_model_loads`

<a id="ster-tune-objective-layer-outside"></a>

### `ster.tune.objective.layer-outside`

- **What failed:** placing the steering vector bi-directional preference optimization learns
- **Cause:** layer {layer} is outside the model's {layers} layers
- **Observed state shown:** --layer {layer}; the model has layers 0 to {last}
- **Fix:** give --layer a layer from 0 to {last}
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/runs/objectives.sh::a_layer_past_the_model_is_refused`

<a id="ster-tune-objective-group-too-small"></a>

### `ster.tune.objective.group-too-small`

- **What failed:** starting group-relative policy optimization
- **Cause:** group-relative policy optimization requires a group of at least two completions, because the group is the baseline
- **Observed state shown:** --group {group}
- **Fix:** give --group at least 2
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/runs/objectives.sh::a_group_of_one_is_refused_before_the_model_loads`

<a id="ster-tune-objective-turns-none"></a>

### `ster.tune.objective.turns-none`

- **What failed:** starting group-relative policy optimization
- **Cause:** group-relative policy optimization requires at least one assistant turn
- **Observed state shown:** --turns {turns}; --group {group}
- **Fix:** give --turns at least 1
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/runs/objectives.sh::no_assistant_turn_is_refused_before_the_model_loads`

<a id="ster-tune-objective-rollout-batch-none"></a>

### `ster.tune.objective.rollout-batch-none`

- **What failed:** starting group-relative policy optimization
- **Cause:** group-relative policy optimization samples at least one completion per forward pass
- **Observed state shown:** --rollout-batch {rows}; --group {group}
- **Fix:** give --rollout-batch at least 1; 1 samples one completion at a time, --group samples a whole group per pass
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/runs/objectives.sh::no_rollout_row_is_refused_before_the_model_loads`

<a id="ster-tune-objective-user-unneeded"></a>

### `ster.tune.objective.user-unneeded`

- **What failed:** starting group-relative policy optimization
- **Cause:** a simulated user writes turns between assistant turns, so it needs turns above one; this run asked for one
- **Observed state shown:** --turns 1 --user-model {user_model}
- **Fix:** give --turns 2 or more for a conversation, or leave out --user-model
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/runs/objectives.sh::a_simulated_user_for_one_turn_is_refused`

<a id="ster-tune-objective-user-missing"></a>

### `ster.tune.objective.user-missing`

- **What failed:** starting group-relative policy optimization
- **Cause:** a conversation of {turns} assistant turns needs a simulated user model or an environment to write the turns in between
- **Observed state shown:** --turns {turns}, no --user-model, no --environment
- **Fix:** name the model that writes the user's turns with --user-model, or the environment that answers each turn with --environment, or give --turns 1
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/runs/objectives.sh::a_conversation_without_a_simulated_user_is_refused`

<a id="ster-tune-objective-policy-beta-negative"></a>

### `ster.tune.objective.policy-beta-negative`

- **What failed:** starting group-relative policy optimization
- **Cause:** group-relative policy optimization requires a finite beta of zero or more
- **Observed state shown:** --beta {value}
- **Fix:** give --beta 0 to switch the KL term off, or a finite number above zero
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/runs/objectives.sh::a_negative_policy_beta_is_refused_before_the_model_loads`

<a id="ster-tune-objective-temperature-unusable"></a>

### `ster.tune.objective.temperature-unusable`

- **What failed:** starting group-relative policy optimization
- **Cause:** group-relative policy optimization requires a temperature above zero; argmax sampling would draw one identical completion per group
- **Observed state shown:** --temperature {value}
- **Fix:** give --temperature a number above zero, such as 1
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/runs/objectives.sh::a_temperature_of_zero_is_refused_before_the_model_loads`

<a id="ster-tune-objective-new-tokens-none"></a>

### `ster.tune.objective.new-tokens-none`

- **What failed:** starting group-relative policy optimization
- **Cause:** max_new_tokens must be greater than zero, or no completion has a token to reward
- **Observed state shown:** --max-new-tokens {tokens}; --max-sequence {max_sequence}
- **Fix:** give --max-new-tokens at least 1
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/runs/objectives.sh::no_new_token_is_refused_before_the_model_loads`

<a id="ster-tune-objective-nucleus-unscored"></a>

### `ster.tune.objective.nucleus-unscored`

- **What failed:** starting group-relative policy optimization
- **Cause:** group-relative policy optimization scores every sampled token under the whole temperature-scaled distribution it was drawn from; a nucleus below 1 draws from a truncated distribution those log-probabilities do not describe, so the update would not be the policy gradient and the KL estimate would be biased
- **Observed state shown:** --top-p {value}
- **Fix:** give --top-p 1, so every completion is drawn from the whole distribution at --temperature
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/runs/objectives.sh::a_nucleus_below_one_is_refused_before_the_model_loads`

<a id="ster-tune-objective-environment-with-user"></a>

### `ster.tune.objective.environment-with-user`

- **What failed:** starting group-relative policy optimization
- **Cause:** an environment writes the user's turns itself, so a simulated user beside it would write them a second time
- **Observed state shown:** --environment {environment} --user-model {user_model}
- **Fix:** give either --environment or --user-model, not both
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/runs/objectives.sh::an_environment_beside_a_simulated_user_is_refused`

<a id="ster-tune-objective-ipo-prompt-absent"></a>

### `ster.tune.objective.ipo-prompt-absent`

- **What failed:** starting {subject} with the {loss} loss
- **Cause:** {loss} divides each side's log-probability by the number of completion tokens, and pair {index} states no prompt, so which of its tokens are the completion is unknown: a question written into both sides would be counted as completion and shrink the margin by its length
- **Observed state shown:** {missing} of {pairs} pairs have no prompt field, the first pair {index}
- **Fix:** give every pair a "prompt" field holding the text both sides answer and write only the answers as positive and negative, or train these pairs with --loss dpo
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/runs/objectives.sh::ipo_on_pairs_without_a_prompt_is_refused`

<a id="ster-tune-objective-loss-setting-missing"></a>

### `ster.tune.objective.loss-setting-missing`

- **What failed:** starting {subject} with the {loss} loss
- **Cause:** the {loss} loss needs --{flag}, {meaning}, and Ster assumes none
- **Observed state shown:** --loss {loss} without --{flag}
- **Fix:** give --{flag}, {example}
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/verbs/preference.sh::a_loss_without_its_setting_is_refused`

<a id="ster-tune-objective-loss-setting-unusable"></a>

### `ster.tune.objective.loss-setting-unusable`

- **What failed:** starting {subject} with the {loss} loss
- **Cause:** --{flag} {value} is not {bound}, and the {loss} loss takes no other
- **Observed state shown:** --{flag} {value}
- **Fix:** give --{flag} {example}
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/verbs/preference.sh::a_loss_setting_out_of_range_is_refused`

<a id="ster-tune-objective-loss-setting-unused"></a>

### `ster.tune.objective.loss-setting-unused`

- **What failed:** starting {subject} with the {loss} loss
- **Cause:** --{flag} is read only by the {reader} loss, and the {loss} loss would ignore it
- **Observed state shown:** --loss {loss} --{flag} {value}
- **Fix:** leave --{flag} out, or train with --loss {reader}
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/verbs/preference.sh::a_setting_another_loss_reads_is_refused`

<a id="ster-tune-objective-reward-prompts-mixed"></a>

### `ster.tune.objective.reward-prompts-mixed`

- **What failed:** starting reward modeling
- **Cause:** the reward model scores a completion inside policy optimization in exactly the rendering it was trained on, prompt and answer or answer alone, and this pair set mixes both, so no one rendering describes it
- **Observed state shown:** {prompted} of {pairs} pairs carry a prompt field; pair {index} does not
- **Fix:** give every pair a "prompt" field, or remove it from every pair
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/runs/objectives.sh::a_reward_set_mixing_prompted_and_bare_pairs_is_refused`

## `ster.tune.update`

check how policy optimization updates on one rollout batch: the updates and mini-batches it takes, the clip of the token or sequence ratio, the truncated importance cap, the overlong buffer and the checkpoints between batches, and draw groups whose rewards differ within the declared cap

Started through: run only by the functionalities that use it. Uses: none. Failure catalogue `ster.tune.update`: 11 declared cause(s) of its own.

<a id="ster-tune-update-update-count-none"></a>

### `ster.tune.update.update-count-none`

- **What failed:** starting group-relative policy optimization
- **Cause:** group-relative policy optimization requires {flag} of at least one
- **Observed state shown:** {flag} 0
- **Fix:** give {flag} a count of at least 1
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/updates/refusals.sh::a_count_of_zero_is_refused_before_the_model_loads`

<a id="ster-tune-update-updates-unclipped"></a>

### `ster.tune.update.updates-unclipped`

- **What failed:** starting group-relative policy optimization
- **Cause:** {steps} optimizer steps on one rollout batch move the policy away from the one that sampled it, and only a clipped ratio bounds how far a token's weight follows it
- **Observed state shown:** --updates-per-batch {updates}; --mini-batches {mini}; --ratio {ratio}; no {low} or {high}
- **Fix:** give {low} and {high}: DAPO clips the token ratio at 0.2 below and 0.28 above, GSPO the sequence ratio at 0.0003 and 0.0004
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/updates/refusals.sh::several_updates_without_a_clip_are_refused`

<a id="ster-tune-update-clip-unusable"></a>

### `ster.tune.update.clip-unusable`

- **What failed:** starting group-relative policy optimization
- **Cause:** a clip bound is how far the ratio may move from one, so {flag} must be a finite number above zero, and a lower bound below one, because a ratio is never negative
- **Observed state shown:** {flag} {value}
- **Fix:** give {flag} a finite number above zero, below 1 for a -low bound
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/updates/refusals.sh::an_unusable_clip_is_refused_before_the_model_loads`

<a id="ster-tune-update-clip-unused"></a>

### `ster.tune.update.clip-unused`

- **What failed:** starting group-relative policy optimization
- **Cause:** {flag} clips the {kind} ratio, and --ratio {ratio} computes the other one, so the bound would clip nothing
- **Observed state shown:** {flag} {value}; --ratio {ratio}
- **Fix:** give --ratio {kind}, or leave {flag} out
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/updates/refusals.sh::a_clip_of_the_other_ratio_is_refused`

<a id="ster-tune-update-mini-batches-exceed-groups"></a>

### `ster.tune.update.mini-batches-exceed-groups`

- **What failed:** starting group-relative policy optimization
- **Cause:** each mini-batch steps on at least one of the step's {groups} groups, so {mini} mini-batches would leave some with nothing to step on
- **Observed state shown:** --mini-batches {mini}; {source} {groups}
- **Fix:** give --mini-batches at most {groups}
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/updates/refusals.sh::more_mini_batches_than_groups_are_refused`

<a id="ster-tune-update-tis-cap-unusable"></a>

### `ster.tune.update.tis-cap-unusable`

- **What failed:** starting group-relative policy optimization
- **Cause:** each token's importance weight between the trainer and the sampler is truncated at --tis-cap, which must be a finite number above zero
- **Observed state shown:** --tis-cap {value}
- **Fix:** give --tis-cap a finite number above zero; Yao et al. truncate at 2
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/updates/refusals.sh::an_unusable_tis_cap_is_refused_before_the_model_loads`

<a id="ster-tune-update-overlong-buffer-unfit"></a>

### `ster.tune.update.overlong-buffer-unfit`

- **What failed:** starting group-relative policy optimization
- **Cause:** the overlong penalty grows over the last --overlong-buffer tokens before --max-new-tokens, so the buffer holds at least one token and no more than the budget
- **Observed state shown:** --overlong-buffer {buffer}; --max-new-tokens {budget}
- **Fix:** give --overlong-buffer from 1 to {budget}
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/updates/refusals.sh::an_overlong_buffer_past_the_budget_is_refused`

<a id="ster-tune-update-checkpoint-mid-batch"></a>

### `ster.tune.update.checkpoint-mid-batch`

- **What failed:** starting group-relative policy optimization
- **Cause:** a checkpoint is written between rollout batches, and each batch takes {steps} optimizer steps, so --checkpoint-every must count whole batches
- **Observed state shown:** --checkpoint-every {every}; --updates-per-batch {updates}; --mini-batches {mini}
- **Fix:** give --checkpoint-every a multiple of {steps}
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/updates/refusals.sh::a_checkpoint_inside_a_batch_is_refused`

<a id="ster-tune-update-resample-cap-reached"></a>

### `ster.tune.update.resample-cap-reached`

- **What failed:** drawing the groups of optimizer step {step}
- **Cause:** dynamic sampling drew the {cap} extra prompts --max-extra-draws allows and holds {kept} of the {wanted} groups whose rewards differ that --groups-per-step asks for
- **Observed state shown:** prompts drawn {drawn}; groups whose rewards were all equal {dropped}
- **Fix:** raise --max-extra-draws, lower --groups-per-step, or give a reward that tells this policy's completions apart
- **Code:** `refused`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/updates/resample.sh::a_spent_resampling_cap_is_refused`

<a id="ster-tune-update-groups-uniform"></a>

### `ster.tune.update.groups-uniform`

- **What failed:** drawing the groups of iteration {iteration}
- **Cause:** dynamic sampling drew every prompt of the iteration and every group's rewards were all equal, so the iteration has no group to step on
- **Observed state shown:** groups whose rewards were all equal {dropped}; --max-extra-draws {cap}
- **Fix:** give a reward that tells this policy's completions apart, or raise --temperature or --max-new-tokens so its completions differ
- **Code:** `refused`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/updates/resample.sh::an_iteration_of_uniform_groups_is_refused`

<a id="ster-tune-update-truncated-all"></a>

### `ster.tune.update.truncated-all`

- **What failed:** stepping on the groups of iteration {iteration}
- **Cause:** every completion of the iteration ran to --max-new-tokens and --mask-truncated leaves every such completion out of the loss, so the iteration has no token to step on
- **Observed state shown:** --mask-truncated; --max-new-tokens {budget}
- **Fix:** raise --max-new-tokens so completions can end on their own, or leave --mask-truncated out
- **Code:** `refused`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/updates/runs.sh::an_iteration_of_truncated_completions_is_refused`

## `ster.tune.examples`

read an example-set file of prompts and completions and check every example carries text

Started through: run only by the functionalities that use it. Uses: `ster.file`. Failure catalogue `ster.tune.examples`: 6 declared cause(s) of its own.

<a id="ster-tune-examples-example-set-missing"></a>

### `ster.tune.examples.example-set-missing`

- **What failed:** reading example set {path}
- **Cause:** no file is there: nothing at {path} is the example set named
- **Observed state shown:** path: {path} ({state}); its directory {parent}; the system answered: {error}
- **Fix:** name an existing example-set file, shaped as docs/examples/tuning/examples.json is; `ls -ln {parent}` shows what that directory holds
- **Code:** `not_found`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/runs/examples.sh::a_missing_example_set_is_refused`

<a id="ster-tune-examples-example-set-empty"></a>

### `ster.tune.examples.example-set-empty`

- **What failed:** reading example set {label}
- **Cause:** example set {label} contains no examples
- **Observed state shown:** examples: 0; name: "{name}"
- **Fix:** add at least one object with a `prompt` and a `completion` text to its examples
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/runs/examples.sh::an_example_set_without_examples_is_refused`

<a id="ster-tune-examples-example-blank"></a>

### `ster.tune.examples.example-blank`

- **What failed:** reading example set {label}
- **Cause:** example set {label} contains an empty prompt or completion
- **Observed state shown:** example {index}: prompt {prompt}, completion {completion}
- **Fix:** give example {index} text in both its prompt and its completion, or remove it
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/runs/examples.sh::an_example_with_an_empty_side_is_refused`

<a id="ster-tune-examples-system-blank"></a>

### `ster.tune.examples.system-blank`

- **What failed:** reading example set {label}
- **Cause:** example set {label} contains an empty system prompt
- **Observed state shown:** example {index}: system {system}
- **Fix:** give example {index} the text of its system turn, or remove its "system" key
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/runs/examples.sh::an_empty_system_prompt_is_refused`

<a id="ster-tune-examples-example-conversation-unfit"></a>

### `ster.tune.examples.example-conversation-unfit`

- **What failed:** reading example set {label}
- **Cause:** row {index} of example set {label} is no conversation an example trains on: {reason}
- **Observed state shown:** row {index}: turns {turns}
- **Fix:** give row {index} turns of system (first only), user, assistant and tool, with at least one assistant turn and tool calls in OpenAI's function shape, as docs/guide/models/chat-format.md writes them; or remove it
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/runs/examples.sh::a_conversation_without_an_assistant_turn_is_refused`

<a id="ster-tune-examples-example-row-unknown"></a>

### `ster.tune.examples.example-row-unknown`

- **What failed:** reading example set {label}
- **Cause:** row {index} of example set {label} is none of the forms an example row is read in: OpenAI's messages, ShareGPT's conversations, Alpaca's instruction and output, or prompt and completion
- **Observed state shown:** row {index}: fields {fields}
- **Fix:** write row {index} in one of those forms, or the set as one object whose `examples` list holds objects with a `prompt` and a `completion` text
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/runs/examples.sh::a_row_of_no_known_form_is_refused`

## `ster.tune.run`

open the adapters a loaded model trains, fingerprint the data for its checkpoints, encode every unit that fits the sequence limit, score what the run measures without training, clip each step's gradient when asked, and take each optimizer step on the device

Started through: run only by the functionalities that use it. Uses: `ster.runtime.encode`, `ster.tensor`, `ster.model.memory`. Failure catalogue `ster.tune.run`: 5 declared cause(s) of its own.

<a id="ster-tune-run-data-unreadable"></a>

### `ster.tune.run.data-unreadable`

- **What failed:** fingerprinting {path} for the run's checkpoints
- **Cause:** the file the run trains on was read at the start and cannot be read again: it was moved, removed or made unreadable while the run started
- **Observed state shown:** path: {path} ({state}); reading it again: error kind {kind}; the system answered: {error}
- **Fix:** leave {path} in place and readable while the run starts, then run again
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/scales/settings.sh::data_removed_while_the_run_starts_is_refused`

<a id="ster-tune-run-nothing-fits"></a>

### `ster.tune.run.nothing-fits`

- **What failed:** encoding the {unit}s to {purpose}
- **Cause:** every {unit} is longer than the sequence limit, so there is nothing to {purpose}
- **Observed state shown:** {count} {unit}s, the shortest {shortest} tokens; the limit is {limit} tokens, the lower of --max-sequence and the model's context
- **Fix:** give --max-sequence at least {shortest}, or shorten the {unit}s
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/scales/settings.sh::a_limit_shorter_than_every_example_is_refused`

<a id="ster-tune-run-side-unpredictable"></a>

### `ster.tune.run.side-unpredictable`

- **What failed:** encoding pair {index}
- **Cause:** pair {index} {side} side encodes to one token, so there is nothing to predict
- **Observed state shown:** {side} side {text} encodes to the token ids {tokens}
- **Fix:** give pair {index}'s {side} side text this model's tokenizer turns into at least one token, or remove the pair
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/scales/settings.sh::a_side_the_tokenizer_drops_is_refused`

<a id="ster-tune-run-step-empty"></a>

### `ster.tune.run.step-empty`

- **What failed:** taking optimizer step {step}
- **Cause:** the step was planned with {forwards} forwards holding {units} {unit}s, so no loss was summed for its backward pass: the planner cuts every step from a non-empty slice of the epoch's order, so this is a defect of Ster, not of the data
- **Observed state shown:** step {step}: {forwards} forwards, {units} {unit}s, {tensors} trained tensors; nothing was written for this step
- **Fix:** report it at https://github.com/wisent-ai/ster/issues with the command and its --batch-size and --accumulation; the run's earlier checkpoints are left as they were
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/scales/settings.sh::a_step_planned_without_units_is_refused`

<a id="ster-tune-run-gradient-not-finite"></a>

### `ster.tune.run.gradient-not-finite`

- **What failed:** clipping the gradient of optimizer step {step}
- **Cause:** the whole gradient of the step's loss has a norm that is not a finite number, so scaling it to --max-grad-norm {max} would write not-a-number into every trained tensor; the step is refused before any tensor moves
- **Observed state shown:** step {step}: gradient norm {norm} over {tensors} trained tensors at learning rate {rate}
- **Fix:** lower --learning-rate or raise --warmup-steps so the run does not diverge, then start it again or --resume it from a checkpoint written before the divergence
- **Code:** `refused`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/scales/settings.sh::a_gradient_that_is_not_finite_is_refused`

## `ster.tune.latest`

read the latest file of a checkpoint directory and resolve the one step directory it names

Started through: run only by the functionalities that use it. Uses: `ster.file`. Failure catalogue `ster.tune.latest`: 1 declared cause(s) of its own.

<a id="ster-tune-latest-latest-invalid"></a>

### `ster.tune.latest.latest-invalid`

- **What failed:** reading {pointer}, which names the newest checkpoint
- **Cause:** it names {name}, which is not one step directory inside {directory}
- **Observed state shown:** latest: {name}
- **Fix:** write the name of one step-* directory of {directory} into {pointer}, or start the run with an empty --checkpoint directory
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/runs/checkpoint.sh::a_latest_pointer_naming_another_place_is_refused`

## `ster.tune.save`

write a run's trained tensors, optimizer moments and position under a new step directory of --checkpoint, name it in latest, and remove the checkpoint it replaces

Started through: run only by the functionalities that use it. Uses: `ster.tune.latest`, `ster.file`. Failure catalogue `ster.tune.save`: 1 declared cause(s) of its own.

<a id="ster-tune-save-clock-unreadable"></a>

### `ster.tune.save.clock-unreadable`

- **What failed:** naming the checkpoint written at step {step}
- **Cause:** the system clock stands before 1970, so the attempt cannot be named by the time it was written
- **Observed state shown:** step: {step}; the clock answered: {error}
- **Fix:** set the system clock to the current time and run again
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/runs/checkpoint.sh::a_clock_before_1970_is_refused`

## `ster.tune.resume`

read the newest checkpoint of --resume, refuse one another run wrote, and put its tensors, optimizer moments, learning rates and position back into this run

Started through: run only by the functionalities that use it. Uses: `ster.tune.latest`, `ster.file`. Failure catalogue `ster.tune.resume`: 13 declared cause(s) of its own.

<a id="ster-tune-resume-no-checkpoint"></a>

### `ster.tune.resume.no-checkpoint`

- **What failed:** finding the newest checkpoint in --resume {directory}
- **Cause:** --resume {directory} holds no checkpoint: no latest pointer in it names one, so no run checkpointed there
- **Observed state shown:** --resume {directory} ({directory_state}); {pointer}: {state}
- **Fix:** give --resume the --checkpoint directory of the run to continue (`ls -ln {directory}` shows what it holds), or start the run without --resume
- **Code:** `not_found`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/runs/checkpoint.sh::resuming_a_directory_without_a_checkpoint_is_refused`

<a id="ster-tune-resume-state-missing"></a>

### `ster.tune.resume.state-missing`

- **What failed:** reading checkpoint state {path}
- **Cause:** the step directory latest names holds no state.json: Ster did not finish writing it there, or it was edited by hand
- **Observed state shown:** path: {path} ({state}); its directory {parent}; the system answered: {error}
- **Fix:** resume from a --checkpoint directory whose latest names a step directory Ster wrote (`ls -ln {parent}` shows what this one holds), or start the run without --resume
- **Code:** `not_found`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/runs/checkpoint.sh::a_checkpoint_without_its_state_is_refused`

<a id="ster-tune-resume-kind-foreign"></a>

### `ster.tune.resume.kind-foreign`

- **What failed:** reading checkpoint state {path}
- **Cause:** {path} says it is {kind}, not a ster tune checkpoint
- **Observed state shown:** kind: {kind}
- **Fix:** resume from a checkpoint Ster wrote, or start the run without --resume
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/runs/checkpoint.sh::a_state_of_another_kind_is_refused`

<a id="ster-tune-resume-foreign-run"></a>

### `ster.tune.resume.foreign-run`

- **What failed:** continuing from checkpoint {checkpoint}
- **Cause:** checkpoint {checkpoint} belongs to another run, so continuing it would train an adapter no single run produced
- **Observed state shown:** {differing}
- **Fix:** run with the model, data and options the checkpoint records, or start the run without --resume
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/runs/checkpoint.sh::a_checkpoint_of_another_run_is_refused`

<a id="ster-tune-resume-tensor-absent"></a>

### `ster.tune.resume.tensor-absent`

- **What failed:** reading the tensors of checkpoint {checkpoint}
- **Cause:** {path} holds no {key}, which this run trains
- **Observed state shown:** missing: {key}
- **Fix:** resume from the checkpoint this run wrote, or start the run without --resume
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/runs/checkpoint.sh::checkpoint_tensors_of_other_targets_are_refused`

<a id="ster-tune-resume-tensor-unfit"></a>

### `ster.tune.resume.tensor-unfit`

- **What failed:** reading the tensors of checkpoint {checkpoint}
- **Cause:** {key} of {path} has another shape than this run trains: the checkpoint was written with another rank, target width or model
- **Observed state shown:** {key}: stored {stored}, trained {trained}
- **Fix:** resume from the checkpoint this run wrote, or start the run without --resume
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/runs/checkpoint.sh::checkpoint_tensors_of_another_rank_are_refused`

<a id="ster-tune-resume-tensor-dtype"></a>

### `ster.tune.resume.tensor-dtype`

- **What failed:** reading the tensors of checkpoint {checkpoint}
- **Cause:** {key} of {path} is stored in another dtype than this run trains it in: Ster checkpoints every adapter and optimizer moment in f32 whatever --precision maps the base at, so another tool rewrote the file
- **Observed state shown:** {key}: stored {stored}, trained {trained}
- **Fix:** resume from a checkpoint directory a Ster run wrote, or start the run without --resume
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/runs/checkpoint.sh::checkpoint_tensors_of_another_dtype_are_refused`

<a id="ster-tune-resume-tensor-extra"></a>

### `ster.tune.resume.tensor-extra`

- **What failed:** reading the tensors of checkpoint {checkpoint}
- **Cause:** {path} holds {key}, which this run does not train
- **Observed state shown:** extra: {key}
- **Fix:** resume from the checkpoint this run wrote, or start the run without --resume
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/runs/checkpoint.sh::checkpoint_tensors_of_more_targets_are_refused`

<a id="ster-tune-resume-position-past-pass"></a>

### `ster.tune.resume.position-past-pass`

- **What failed:** continuing the {objective} run from its checkpoint
- **Cause:** the checkpoint's position stands {within} steps into pass {pass}, and this run plans {steps} steps for that pass: the state was edited, or the data, batch or accumulation it was planned with changed
- **Observed state shown:** {position}; this run's pass {pass}: {steps} steps
- **Fix:** resume with the data and settings the checkpoint was written with, from an earlier --checkpoint directory, or start the run without --resume
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/runs/checkpoint.sh::a_position_past_its_pass_is_refused`

<a id="ster-tune-resume-running-report-foreign"></a>

### `ster.tune.resume.running-report-foreign`

- **What failed:** continuing the {objective} run from its checkpoint
- **Cause:** the running report the checkpoint's position carries is not the one a {objective} run keeps: the state was edited, or another objective wrote it
- **Observed state shown:** {position}; the report reader answered: {error}
- **Fix:** resume from a checkpoint a {objective} run wrote, or start the run without --resume
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/runs/checkpoint.sh::a_running_report_of_another_form_is_refused`

<a id="ster-tune-resume-epoch-lossless"></a>

### `ster.tune.resume.epoch-lossless`

- **What failed:** closing epoch {epoch} of the resumed {objective} run
- **Cause:** the checkpoint's position puts the run at the end of epoch {epoch}, and its running report records no step of that epoch, so the epoch has no mean loss: the state was edited
- **Observed state shown:** {position}; steps recorded for the epoch: 0
- **Fix:** resume from an earlier --checkpoint directory, or start the run without --resume
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/runs/checkpoint.sh::an_epoch_the_report_records_no_step_of_is_refused`

<a id="ster-tune-resume-run-lossless"></a>

### `ster.tune.resume.run-lossless`

- **What failed:** reporting the resumed {objective} run
- **Cause:** the resumed run took its last step, and the checkpoint's running report records no first or final loss for the steps its position says were taken: the state was edited
- **Observed state shown:** {position}; first loss, final loss or epoch means absent from the report
- **Fix:** resume from an earlier --checkpoint directory, or start the run without --resume
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/runs/checkpoint.sh::a_report_without_its_losses_is_refused`

<a id="ster-tune-resume-checkpoint-unfetched"></a>

### `ster.tune.resume.checkpoint-unfetched`

- **What failed:** fetching the newest checkpoint of --resume {directory} from {source}
- **Cause:** this host does not hold --resume {directory}, and the checkpoint its run sent off its host could not be fetched from Stado's object store
- **Observed state shown:** {error}
- **Fix:** fix what Stado names (`stado storage objects ster runs/` lists the runs kept), or give --resume a checkpoint directory this host holds
- **Code:** `infra_down`, exit 69; retrying unchanged can help
- **Test:** `tests/tuning/runs/checkpoint.sh::a_resume_this_host_does_not_hold_is_fetched`

## `ster.tune.ranks`

join a run's ranks at the rendezvous rank 0 listens at, link them into a ring, average each step's gradients around it and share the weights each rank updates, every rank failing with the rank that failed named

Started through: run only by the functionalities that use it. Uses: none. Failure catalogue `ster.tune.ranks`: 10 declared cause(s) of its own.

<a id="ster-tune-ranks-rank-outside"></a>

### `ster.tune.ranks.rank-outside`

- **What failed:** joining the run's {world} ranks
- **Cause:** --world-rank {rank} names no rank of a world of {world}; ranks count from 0 to {last}
- **Observed state shown:** --world-size {world} --world-rank {rank}
- **Fix:** give each of the {world} processes its own --world-rank from 0 to {last}
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/ranks/distributed.sh::a_rank_outside_the_world_is_refused`

<a id="ster-tune-ranks-rendezvous-unbound"></a>

### `ster.tune.ranks.rendezvous-unbound`

- **What failed:** listening for the run's other ranks at {address} as rank 0
- **Cause:** rank 0 cannot listen at the --rendezvous address, so no other rank can join it
- **Observed state shown:** --rendezvous {address}; the system answered: {error}
- **Fix:** give --rendezvous a host:port of this machine that no other program listens on, the same on every rank
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/ranks/distributed.sh::a_rendezvous_rank_zero_cannot_listen_at_is_refused`

<a id="ster-tune-ranks-rendezvous-unreachable"></a>

### `ster.tune.ranks.rendezvous-unreachable`

- **What failed:** joining rank 0 at {address} as rank {rank}
- **Cause:** rank 0 did not answer at the --rendezvous address within --rank-timeout {timeout} seconds
- **Observed state shown:** --rendezvous {address}; the last attempt: {error}
- **Fix:** start rank 0 with the same --rendezvous, or give --rank-timeout room for it to start
- **Code:** `timeout`, exit 69; retrying unchanged can help
- **Test:** `tests/tuning/ranks/distributed.sh::a_rank_zero_that_never_starts_is_named`

<a id="ster-tune-ranks-ranks-missing"></a>

### `ster.tune.ranks.ranks-missing`

- **What failed:** waiting at {address} for the run's {world} ranks
- **Cause:** rank {missing} did not join within --rank-timeout {timeout} seconds
- **Observed state shown:** joined: {joined}; missing: {missing}
- **Fix:** start every rank from 0 to {last} with --rendezvous {address}, or give --rank-timeout room for them to start
- **Code:** `timeout`, exit 69; retrying unchanged can help
- **Test:** `tests/tuning/ranks/distributed.sh::a_rank_that_never_joins_is_named`

<a id="ster-tune-ranks-world-disagrees"></a>

### `ster.tune.ranks.world-disagrees`

- **What failed:** admitting rank {rank} to the run at {address}
- **Cause:** rank {rank} declares a world of {declared} ranks and rank 0 a world of {world}
- **Observed state shown:** rank {rank}: --world-size {declared}; rank 0: --world-size {world}
- **Fix:** start every rank with the same command and data, differing only in --world-rank
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/ranks/distributed.sh::ranks_that_disagree_on_the_world_size_are_refused`

<a id="ster-tune-ranks-rank-twice"></a>

### `ster.tune.ranks.rank-twice`

- **What failed:** admitting rank {rank} to the run at {address}
- **Cause:** two processes declare --world-rank {rank}, so one rank of the world has two processes and another none
- **Observed state shown:** --world-rank {rank} joined from {first} and from {second}
- **Fix:** give each process its own --world-rank from 0 to {last}
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/ranks/distributed.sh::two_processes_with_one_rank_are_refused`

<a id="ster-tune-ranks-rank-failed"></a>

### `ster.tune.ranks.rank-failed`

- **What failed:** {phase} as rank {rank}
- **Cause:** rank {failed} stopped, so the run's ranks can no longer take a step together and every rank stops
- **Observed state shown:** {observed}
- **Fix:** read rank {failed}'s own refusal on its standard error, repair what it names, and start every rank again, with --resume when a checkpoint was written
- **Code:** `refused`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/ranks/distributed.sh::a_rank_that_fails_is_named_by_the_others`

<a id="ster-tune-ranks-rank-silent"></a>

### `ster.tune.ranks.rank-silent`

- **What failed:** {phase} as rank {rank}
- **Cause:** rank {failed} sent nothing for --rank-timeout {timeout} seconds: it, or a rank waiting on another before it in the ring, stopped answering
- **Observed state shown:** waiting on rank {failed} at {address} since the step began
- **Fix:** find what holds rank {failed} (a stopped process, a full disk, a lost link), or give --rank-timeout room for the slowest step, then start every rank again with --resume
- **Code:** `timeout`, exit 69; retrying unchanged can help
- **Test:** `tests/tuning/ranks/distributed.sh::a_rank_that_stops_answering_is_named`

<a id="ster-tune-ranks-ranks-diverge"></a>

### `ster.tune.ranks.ranks-diverge`

- **What failed:** {phase} as rank {rank}
- **Cause:** rank {failed} sent {sent} values where this rank holds {held}: the two ranks train different tensors
- **Observed state shown:** rank {failed}: {sent} values; rank {rank}: {held} values
- **Fix:** start every rank with the same command and data, differing only in --world-rank
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/ranks/distributed.sh::ranks_training_different_adapters_are_refused`

<a id="ster-tune-ranks-collective-failed"></a>

### `ster.tune.ranks.collective-failed`

- **What failed:** {phase} over NCCL as rank {rank} of {world}
- **Cause:** NCCL refused the collective on this rank's CUDA device
- **Observed state shown:** NCCL answered: {error}
- **Fix:** check that every rank sees its own CUDA device and that NCCL's library is installed on every machine (NCCL_DEBUG=INFO says where it stops), then start every rank again with --resume
- **Code:** `infra_down`, exit 69; retrying unchanged can help
- **Test:** `tests/tuning/ranks/nccl.sh::a_collective_nccl_refuses_is_named`

## `ster.tune.full`

map every base weight of a model as a trained f32 tensor, check that a step reaches what the decoder computes with, and write the trained weights back as a checkpoint beside the source's config and tokenizer

Started through: run only by the functionalities that use it. Uses: none. Failure catalogue `ster.tune.full`: 5 declared cause(s) of its own.

<a id="ster-tune-full-full-precision"></a>

### `ster.tune.full.full-precision`

- **What failed:** starting a full-parameter run of {subject}
- **Cause:** --full trains the base weights themselves, and a weight held at {precision} rounds away an update below its own ulp, so every base weight is held and stepped in f32
- **Observed state shown:** --full --precision {precision}
- **Fix:** leave --precision at f32 with --full, or train adapters (drop --full) at {precision}
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/ranks/full.sh::a_full_run_in_half_precision_is_refused`

<a id="ster-tune-full-full-reference"></a>

### `ster.tune.full.full-reference`

- **What failed:** starting a full-parameter run of group-relative policy optimization
- **Cause:** the KL term is measured against a frozen reference, and --full trains the base weights the reference otherwise is, so without a reference of its own the reference would move with the policy and the term would be zero
- **Observed state shown:** --full --beta {beta} without --reference
- **Fix:** give --reference local (a frozen copy of the base, split and sharded as the policy is) or --reference URL (a `ster serve` of the base model), or give --beta 0
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/ranks/full.sh::a_full_policy_run_with_a_kl_term_is_refused`

<a id="ster-tune-full-full-stale"></a>

### `ster.tune.full.full-stale`

- **What failed:** opening every base weight of {model} to train
- **Cause:** the decoder holds {count} tensors it computed from the stored weights when it was built, so a step would change the stored weights and leave these as they were
- **Observed state shown:** {count} derived tensors, shaped {shapes}
- **Fix:** train adapters on this model (drop --full); full-parameter training reads only decoders that hold their stored weights as they are
- **Code:** `refused`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/ranks/full.sh::a_decoder_that_copies_its_weights_is_refused`

<a id="ster-tune-full-full-gguf"></a>

### `ster.tune.full.full-gguf`

- **What failed:** starting a full-parameter run of {model}
- **Cause:** {model} is one GGUF file of quantized tensors, and a full-parameter run writes every trained weight back in the layout and dtype its source stored it in
- **Observed state shown:** {model}: GGUF weights {files}
- **Fix:** train the safetensors release of {model} with --full, or train adapters (drop --full) on this file
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/ranks/full.sh::a_full_run_of_a_gguf_model_is_refused`

<a id="ster-tune-full-full-unstored"></a>

### `ster.tune.full.full-unstored`

- **What failed:** writing the trained weights of {model} to {output}
- **Cause:** the decoder trained {name}, which {model}'s weight files store under no name of that form: its release names its tensors its own way
- **Observed state shown:** trained {name}; the weight files hold {stored} tensors
- **Fix:** train adapters (drop --full) on this model, whose names the adapter placement maps
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/ranks/full.sh::a_trained_weight_the_source_does_not_store_is_refused`

## `ster.tune.parallel`

lay the ranks out as data-parallel groups of tensor-parallel ranks, split each projection by columns or rows across a tensor-parallel group, shard it across a data-parallel group, and keep every rank's collectives in step

Started through: run only by the functionalities that use it. Uses: none. Failure catalogue `ster.tune.parallel`: 8 declared cause(s) of its own.

<a id="ster-tune-parallel-mesh-indivisible"></a>

### `ster.tune.parallel.mesh-indivisible`

- **What failed:** laying out the run's {world} ranks
- **Cause:** --world-size {world} is not a multiple of --tensor-parallel {tensor}, so the ranks cannot form whole tensor-parallel groups
- **Observed state shown:** --world-size {world} --tensor-parallel {tensor}
- **Fix:** give --world-size a multiple of --tensor-parallel: data-parallel groups times tensor-parallel ranks
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/ranks/parallel.sh::a_world_that_is_no_multiple_of_the_split_is_refused`

<a id="ster-tune-parallel-split-disagrees"></a>

### `ster.tune.parallel.split-disagrees`

- **What failed:** admitting rank {rank} to the run at {address}
- **Cause:** rank {rank} splits every projection across {declared} tensor-parallel ranks and rank 0 across {tensor}, so the ranks would hold slices of different widths
- **Observed state shown:** rank {rank}: --tensor-parallel {declared}; rank 0: --tensor-parallel {tensor}
- **Fix:** start every rank with the same --tensor-parallel
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/ranks/parallel.sh::ranks_that_disagree_on_the_split_are_refused`

<a id="ster-tune-parallel-parallel-unfull"></a>

### `ster.tune.parallel.parallel-unfull`

- **What failed:** starting {subject} with {flag}
- **Cause:** {flag} splits or shards the base weights a full-parameter run trains, and this run trains adapters
- **Observed state shown:** {flag} without --full
- **Fix:** add --full, or leave {flag} out to train adapters data-parallel
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/ranks/parallel.sh::a_split_without_full_is_refused`

<a id="ster-tune-parallel-tp-unsplittable"></a>

### `ster.tune.parallel.tp-unsplittable`

- **What failed:** splitting {model} across {tensor} tensor-parallel ranks
- **Cause:** {model} has {features}, which the column and row split of separate query, key, value, output, gate, up and down projections does not divide
- **Observed state shown:** {features}
- **Fix:** train {model} with --tensor-parallel 1, data-parallel or with --shard-parameters
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/ranks/parallel.sh::a_decoder_the_split_cannot_divide_is_refused`

<a id="ster-tune-parallel-tp-indivisible"></a>

### `ster.tune.parallel.tp-indivisible`

- **What failed:** splitting {model} across {tensor} tensor-parallel ranks
- **Cause:** {what} is {count}, which {tensor} ranks cannot share in equal whole parts
- **Observed state shown:** {what}: {count}; --tensor-parallel {tensor}
- **Fix:** give --tensor-parallel a divisor of {count}
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/ranks/parallel.sh::a_split_that_does_not_divide_the_heads_is_refused`

<a id="ster-tune-parallel-parallel-unreached"></a>

### `ster.tune.parallel.parallel-unreached`

- **What failed:** checking that every split or sharded weight of {model} is read through the projection it is split for
- **Cause:** {count} of the {total} split or sharded projections were not read through it during a forward pass, or the pass's logits were not finite: the decoder reads those weights some other way, and a step would train a weight the decoder does not compute with
- **Observed state shown:** unread: {unread}; logits finite: {finite}
- **Fix:** train {model} without --tensor-parallel and --shard-parameters
- **Code:** `refused`, exit 1; retrying unchanged will not help
- **Test:** `src/distributed/parallel/probe.rs::a_projection_read_outside_the_split_is_refused`

<a id="ster-tune-parallel-sharded-sampling"></a>

### `ster.tune.parallel.sharded-sampling`

- **What failed:** starting group-relative policy optimization with --shard-parameters
- **Cause:** a rank that samples its own rollouts with sharded weights would gather every projection's weight from the other ranks once per sampled token, and the ranks' rollouts end at different lengths
- **Observed state shown:** --shard-parameters without --rollout-server
- **Fix:** give --rollout-server the address of a `ster serve --weights-token-env NAME` of the same model, which samples the rollouts and takes every step's weights
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/ranks/parallel.sh::sharded_policy_optimization_without_a_rollout_server_is_refused`

<a id="ster-tune-parallel-parallel-external"></a>

### `ster.tune.parallel.parallel-external`

- **What failed:** starting group-relative policy optimization across {tensor} tensor-parallel ranks
- **Cause:** the rewards come from {source}, which every tensor-parallel rank of a group would ask on its own, and ranks that read different rewards would step their slices of one model toward different policies
- **Observed state shown:** --tensor-parallel {tensor} with rewards from {source}
- **Fix:** score with the length reward or a reward artifact, or train with --tensor-parallel 1
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/ranks/parallel.sh::tensor_parallel_policy_optimization_against_an_outside_service_is_refused`

## `ster.tune.remote`

sample rollouts with the current policy on a rollout server and push it every step's weights, and score a frozen reference's log-probabilities on a reference server

Started through: run only by the functionalities that use it. Uses: none. Failure catalogue `ster.tune.remote`: 7 declared cause(s) of its own.

<a id="ster-tune-remote-remote-unreachable"></a>

### `ster.tune.remote.remote-unreachable`

- **What failed:** {what} at {url}
- **Cause:** no answer came from the server
- **Observed state shown:** transport error ({kind}): {error}
- **Fix:** start `ster serve` of the same model at {url}
- **Code:** `infra_down`, exit 69; retrying unchanged can help
- **Test:** `tests/tuning/ranks/remote.rs::tuning_ranks_remote_refuses_what_it_cannot_do_and_does_the_rest`

<a id="ster-tune-remote-remote-refused"></a>

### `ster.tune.remote.remote-refused`

- **What failed:** {what} at {url}
- **Cause:** the server answered HTTP {status}
- **Observed state shown:** HTTP {status}: {body}
- **Fix:** give the address of a `ster serve` that offers {path}; a 401 or 403 means its --weights-token-env token is not the one this run sends
- **Code:** `refused`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/ranks/remote.rs::tuning_ranks_remote_refuses_what_it_cannot_do_and_does_the_rest`

<a id="ster-tune-remote-remote-answer"></a>

### `ster.tune.remote.remote-answer`

- **What failed:** reading the answer to {what} from {url}
- **Cause:** the answer is not {shape}
- **Observed state shown:** {error}; answer: {body}
- **Fix:** give the address of a `ster serve` of this version, whose answers carry {shape}
- **Code:** `refused`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/ranks/remote.rs::tuning_ranks_remote_refuses_what_it_cannot_do_and_does_the_rest`

<a id="ster-tune-remote-weights-token-absent"></a>

### `ster.tune.remote.weights-token-absent`

- **What failed:** reading the token the rollout server takes weights with
- **Cause:** the environment variable {name} that --weights-token-env names is {state}, and the rollout server takes a step's weights only with its token
- **Observed state shown:** --weights-token-env {name}: {state}
- **Fix:** export {name} as the token the rollout server was started with
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/ranks/remote.sh::a_weights_token_that_is_not_set_is_refused`

<a id="ster-tune-remote-remote-images"></a>

### `ster.tune.remote.remote-images`

- **What failed:** reading the rollouts of prompt {index} through {url}
- **Cause:** the prompt shows images, and a rollout or reference server is sent token ids alone
- **Observed state shown:** prompt {index}: {count} images
- **Fix:** train prompts with images without --rollout-server and with --reference local, or give prompts without images
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/ranks/remote.rs::tuning_ranks_remote_refuses_what_it_cannot_do_and_does_the_rest`

<a id="ster-tune-remote-remote-version"></a>

### `ster.tune.remote.remote-version`

- **What failed:** pushing the weights of step {step} to {url}
- **Cause:** the server answered that it holds version {held}, not the version {step} just sent: another run pushes to the same server
- **Observed state shown:** sent version {step}; the server holds {held}
- **Fix:** give every run a rollout server of its own
- **Code:** `refused`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/ranks/remote.rs::tuning_ranks_remote_refuses_what_it_cannot_do_and_does_the_rest`

<a id="ster-tune-remote-remote-unfull"></a>

### `ster.tune.remote.remote-unfull`

- **What failed:** starting group-relative policy optimization with --rollout-server
- **Cause:** the rollout server is pushed every step's weights as a checkpoint directory it loads, which a full-parameter run writes and an adapter run does not
- **Observed state shown:** --rollout-server without --full
- **Fix:** add --full, or leave --rollout-server out to sample the adapters locally
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/ranks/remote.sh::a_rollout_server_for_an_adapter_run_is_refused`

## `ster.tune.reward`

resolve --reward to the length reward, an outside scorer posted the prompt and text over HTTP (never the prompt's images), or a reward artifact rendering each completion as it was trained, after its prompt's images when its pairs showed images, and score each sampled completion with it

Started through: run only by the functionalities that use it. Uses: none. Failure catalogue `ster.tune.reward`: 20 declared cause(s) of its own.

<a id="ster-tune-reward-source-blank"></a>

### `ster.tune.reward.source-blank`

- **What failed:** choosing where the reward comes from
- **Cause:** group-relative policy optimization requires a reward source; pass length or a reward artifact
- **Observed state shown:** --reward {value}
- **Fix:** give --reward length, the path of an artifact ster tune reward wrote, or https://<host>/<path>#/<json pointer> of a scorer
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/runs/reward.sh::a_blank_reward_source_is_refused_before_the_model_loads`

<a id="ster-tune-reward-source-unknown"></a>

### `ster.tune.reward.source-unknown`

- **What failed:** choosing where the reward comes from
- **Cause:** reward source {value} is neither the keyword length nor a file that exists
- **Observed state shown:** --reward {value}
- **Fix:** give --reward length, the path of an artifact ster tune reward wrote, or https://<host>/<path>#/<json pointer> of a scorer
- **Code:** `not_found`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/runs/reward.sh::a_reward_source_that_names_nothing_is_refused`

<a id="ster-tune-reward-scorer-field-absent"></a>

### `ster.tune.reward.scorer-field-absent`

- **What failed:** reading the reward scorer --reward names
- **Cause:** reward scorer {value} names no field: end it with #/<json pointer> to the reward, for example #/score
- **Observed state shown:** --reward {value}
- **Fix:** end --reward with #/ and the JSON pointer of the number the scorer answers, such as #/score
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/runs/reward.sh::a_scorer_without_a_field_is_refused`

<a id="ster-tune-reward-scorer-pointer-invalid"></a>

### `ster.tune.reward.scorer-pointer-invalid`

- **What failed:** reading the reward scorer --reward names
- **Cause:** reward scorer field {pointer} is not a JSON pointer; it starts with /
- **Observed state shown:** --reward {value}
- **Fix:** write the field after # as a JSON pointer, such as #/score or #/result/0
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/runs/reward.sh::a_scorer_field_that_is_no_pointer_is_refused`

<a id="ster-tune-reward-bearer-empty"></a>

### `ster.tune.reward.bearer-empty`

- **What failed:** reading STER_REWARD_BEARER for {service}
- **Cause:** STER_REWARD_BEARER is present but empty
- **Observed state shown:** STER_REWARD_BEARER: {bytes} bytes, all whitespace; {service}: {url}
- **Fix:** set STER_REWARD_BEARER to the bearer token of {service}, or unset it for one that needs none
- **Code:** `auth`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/runs/reward.sh::an_empty_scorer_bearer_is_refused`

<a id="ster-tune-reward-bearer-not-unicode"></a>

### `ster.tune.reward.bearer-not-unicode`

- **What failed:** reading STER_REWARD_BEARER for {service}
- **Cause:** STER_REWARD_BEARER is not valid Unicode, so it cannot be sent as a header
- **Observed state shown:** STER_REWARD_BEARER holds {bytes} bytes that are not UTF-8; {service}: {url}
- **Fix:** set STER_REWARD_BEARER to the bearer token of {service} as text
- **Code:** `auth`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/runs/reward.sh::a_scorer_bearer_that_is_not_text_is_refused`

<a id="ster-tune-reward-scorer-unreachable"></a>

### `ster.tune.reward.scorer-unreachable`

- **What failed:** asking the reward scorer {url} for the score of one completion
- **Cause:** no answer came from the reward scorer {url}: nothing listens there, its name does not resolve, or the connection broke
- **Observed state shown:** url: {url}; the client's error kind {kind}; it answered: {error}
- **Fix:** start the scorer at {url} or name one that answers in --reward, then run again
- **Code:** `infra_down`, exit 69; retrying unchanged can help
- **Test:** `tests/tuning/runs/reward.sh::a_scorer_nothing_listens_at_is_refused`

<a id="ster-tune-reward-scorer-refused"></a>

### `ster.tune.reward.scorer-refused`

- **What failed:** asking the reward scorer {url} for the score of one completion
- **Cause:** the reward scorer {url} answered HTTP {status}, which says the request itself is wrong: it takes another body than an object of `prompt` and `text` or another address
- **Observed state shown:** HTTP {status}; STER_REWARD_BEARER {bearer}; the scorer's body: {body}
- **Fix:** name in --reward the scorer address that takes an object of `prompt` and `text`; the scorer's body says what it expected
- **Code:** `refused`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/runs/reward.sh::a_scorer_answering_an_error_status_is_refused`

<a id="ster-tune-reward-scorer-unauthorized"></a>

### `ster.tune.reward.scorer-unauthorized`

- **What failed:** asking the reward scorer {url} for the score of one completion
- **Cause:** the reward scorer {url} answered HTTP {status}: it does not accept the bearer token sent, or wants one and none was sent
- **Observed state shown:** HTTP {status}; STER_REWARD_BEARER {bearer}; the scorer's body: {body}
- **Fix:** set STER_REWARD_BEARER to a token the scorer at {url} accepts, then run again
- **Code:** `auth`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/runs/reward.sh::a_scorer_refusing_the_bearer_is_refused`

<a id="ster-tune-reward-scorer-limited"></a>

### `ster.tune.reward.scorer-limited`

- **What failed:** asking the reward scorer {url} for the score of one completion
- **Cause:** the reward scorer {url} answered HTTP 429: it limits how often it is asked, and this run passed the limit
- **Observed state shown:** HTTP {status}; the scorer's body: {body}
- **Fix:** run again after a while, or score fewer completions per prompt (--group)
- **Code:** `rate_limit`, exit 69; retrying unchanged can help
- **Test:** `tests/tuning/runs/reward.sh::a_scorer_limiting_requests_is_refused`

<a id="ster-tune-reward-scorer-failing"></a>

### `ster.tune.reward.scorer-failing`

- **What failed:** asking the reward scorer {url} for the score of one completion
- **Cause:** the reward scorer {url} answered HTTP {status}: it failed on its side, so the request was right and the scorer could not score it
- **Observed state shown:** HTTP {status}; the scorer's body: {body}
- **Fix:** run again once the scorer at {url} serves; its own log says why it failed
- **Code:** `infra_down`, exit 69; retrying unchanged can help
- **Test:** `tests/tuning/runs/reward.sh::a_scorer_failing_on_its_side_is_refused`

<a id="ster-tune-reward-scorer-answer-unreadable"></a>

### `ster.tune.reward.scorer-answer-unreadable`

- **What failed:** reading the reward scorer's answer from {url}
- **Cause:** the answer could not be read whole: the connection broke off midway, or its body does not decode as the Content-Encoding the scorer declared
- **Observed state shown:** url: {url}; error kind {kind}; the client answered: {error}
- **Fix:** run again; when it repeats, check that the scorer at {url} finishes its answers and encodes them as its Content-Encoding header says
- **Code:** `infra_down`, exit 69; retrying unchanged can help
- **Test:** `tests/tuning/runs/reward.sh::a_scorer_answer_that_does_not_decode_is_refused`

<a id="ster-tune-reward-scorer-not-text"></a>

### `ster.tune.reward.scorer-not-text`

- **What failed:** reading the reward scorer's answer from {url}
- **Cause:** the scorer {url} answered bytes that are not UTF-8 text, and a score is read from a JSON document
- **Observed state shown:** url: {url}; reading the answer as UTF-8: {error}
- **Fix:** name a scorer address in --reward that answers a JSON document
- **Code:** `refused`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/runs/reward.sh::a_scorer_answer_that_is_not_text_is_refused`

<a id="ster-tune-reward-scorer-not-json"></a>

### `ster.tune.reward.scorer-not-json`

- **What failed:** reading the reward scorer's answer from {url}
- **Cause:** the reward scorer {url} answered text that is not JSON, and a score is read from a JSON document
- **Observed state shown:** answer ({size} bytes): {body}; the JSON reader stopped at line {line}, column {column}: {error}
- **Fix:** name a scorer address in --reward that answers a JSON document
- **Code:** `refused`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/runs/reward.sh::a_scorer_answer_that_is_not_json_is_refused`

<a id="ster-tune-reward-scorer-no-number"></a>

### `ster.tune.reward.scorer-no-number`

- **What failed:** reading the reward scorer's answer from {url}
- **Cause:** the reward scorer {url} answered without a number at {pointer}
- **Observed state shown:** answer: {body}
- **Fix:** point the #/ fragment of --reward at the number the scorer answers
- **Code:** `refused`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/runs/reward.sh::a_scorer_answer_without_the_number_is_refused`

<a id="ster-tune-reward-reward-not-finite"></a>

### `ster.tune.reward.reward-not-finite`

- **What failed:** summing the rewards of conversation {conversation} of the {group} sampled for one prompt
- **Cause:** the conversation's reward is not a finite number: the reward source answered an infinite or NaN reward for a turn, or the turns' rewards summed past the largest finite number, so no advantage can be taken from it; the group is refused before a policy update
- **Observed state shown:** after turn {turn}: this turn's reward {score}, the sum {total}; reward source: {source}
- **Fix:** use a reward source that answers finite numbers: a scorer whose number stays below 1e300, or a reward artifact trained without diverging
- **Code:** `refused`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/runs/reward.sh::rewards_that_are_not_finite_are_refused`

<a id="ster-tune-reward-group-spread-not-finite"></a>

### `ster.tune.reward.group-spread-not-finite`

- **What failed:** normalizing the rewards of the group sampled for one prompt
- **Cause:** every conversation's reward is finite, and the group's mean or variance is not: the rewards are so large that their sum overflows, or lie so far apart that their squared spread does, so no advantage can be taken from them; the group is refused before a policy update
- **Observed state shown:** {count} conversations, rewards {rewards}: mean {mean}, variance {variance}; reward source: {source}
- **Fix:** use a reward source whose numbers stay below 1e150, so their squares stay finite: rescale the scorer's answer
- **Code:** `refused`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/runs/reward.sh::rewards_too_large_to_average_are_refused`

<a id="ster-tune-reward-rendering-unrecorded"></a>

### `ster.tune.reward.rendering-unrecorded`

- **What failed:** loading the reward artifact {path} as the judge
- **Cause:** the artifact's training report does not record {field}, so how its pairs were rendered is unknown, and a judge scoring completions in another rendering than it was trained on reads a space it was not fitted in: it was written by an older Ster or edited by hand
- **Observed state shown:** the report's {field}: {value}
- **Fix:** train the reward artifact again with ster tune reward, which records the chat template, whether its pairs carried prompts and whether they showed images
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/runs/reward.sh::a_reward_artifact_without_its_rendering_is_refused`

<a id="ster-tune-reward-rendering-lost"></a>

### `ster.tune.reward.rendering-lost`

- **What failed:** loading the reward artifact {path} as the judge
- **Cause:** the reward artifact was trained on pairs its model's chat template rendered, and the model now resolves no template, so its completions cannot be rendered the way the judge was trained on them
- **Observed state shown:** chat template when trained: applied; now: {status}
- **Fix:** give the model back the tokenizer_config.json or chat_template.jinja it was trained with, or train the reward artifact again on the model as it is
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/runs/reward.sh::a_reward_artifact_whose_template_is_gone_is_refused`

<a id="ster-tune-reward-images-unshown"></a>

### `ster.tune.reward.images-unshown`

- **What failed:** judging the completions of prompt {index} with the reward artifact {path}
- **Cause:** prompt {index} shows {count} image(s), and the reward artifact was trained on pairs without images, so it would judge answers about images it has never been shown, and its scores would look ordinary
- **Observed state shown:** prompt {index}: {count} image(s); the artifact's pair_images: false
- **Fix:** train the reward artifact with ster tune reward on pairs that show the images, or give prompts without images
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/runs/reward.sh::a_text_reward_artifact_is_refused_for_prompts_with_images`

## `ster.tune.rollout`

sample the conversations of one policy-optimization group: the policy's assistant turns and, above one turn, the simulated user's turns between them

Started through: run only by the functionalities that use it. Uses: none. Failure catalogue `ster.tune.rollout`: 3 declared cause(s) of its own.

<a id="ster-tune-rollout-user-template-absent"></a>

### `ster.tune.rollout.user-template-absent`

- **What failed:** loading the simulated user {model}
- **Cause:** the simulated user {model} publishes no chat template, so it cannot write a user's turn in a conversation
- **Observed state shown:** chat template of {model}: {status}
- **Fix:** give --user-model a chat model whose tokenizer_config.json carries a chat_template
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/runs/objectives.sh::a_simulated_user_without_a_chat_template_is_refused`

<a id="ster-tune-rollout-conversation-too-long"></a>

### `ster.tune.rollout.conversation-too-long`

- **What failed:** sampling assistant turn {turn} of a conversation
- **Cause:** turn {turn} needs {context} conversation tokens plus {sampled} sampled tokens, past the {limit} token limit
- **Observed state shown:** turn {turn}: {context} + {sampled} tokens; limit {limit}
- **Fix:** lower --turns or --max-new-tokens, or raise --max-sequence
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/runs/objectives.sh::a_conversation_past_the_limit_is_refused`

<a id="ster-tune-rollout-turn-empty"></a>

### `ster.tune.rollout.turn-empty`

- **What failed:** sampling assistant turn {turn} of a conversation
- **Cause:** assistant turn {turn} of a sampled conversation was empty: its first token ended the sequence, so it has nothing to take a gradient through, and dropping it would bias the group's baseline
- **Observed state shown:** turn {turn}: 0 tokens
- **Fix:** raise --temperature so the policy draws other first tokens, or train the policy with ster tune sft first so it answers these prompts
- **Code:** `refused`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/runs/objectives.sh::an_empty_assistant_turn_is_refused`

## `ster.tune.environment`

post the conversation so far to the environment --environment names after every assistant turn, and read its observation, whether the conversation is done, and the reward of the turn it saw; the bearer is read as the reward scorer reads it

Started through: run only by the functionalities that use it. Uses: `ster.tune.reward`. Failure catalogue `ster.tune.environment`: 12 declared cause(s) of its own.

<a id="ster-tune-environment-environment-not-http"></a>

### `ster.tune.environment.environment-not-http`

- **What failed:** reading the environment --environment names
- **Cause:** the environment {value} is not an http:// or https:// address, and an environment is asked over HTTP after every assistant turn
- **Observed state shown:** --environment {value}
- **Fix:** give --environment the http(s):// address that takes the conversation as a JSON object of messages, each a [role, text] pair
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/environment/protocol.sh::an_environment_that_is_no_address_is_refused`

<a id="ster-tune-environment-environment-unreachable"></a>

### `ster.tune.environment.environment-unreachable`

- **What failed:** asking the environment {url} for its answer to the conversation so far
- **Cause:** no answer came from the environment {url}: nothing listens there, its name does not resolve, or the connection broke
- **Observed state shown:** url: {url}; the client's error kind {kind}; it answered: {error}
- **Fix:** start the environment at {url} or name one that answers in --environment, then run again
- **Code:** `infra_down`, exit 69; retrying unchanged can help
- **Test:** `tests/tuning/environment/protocol.sh::an_environment_nothing_listens_at_is_refused`

<a id="ster-tune-environment-environment-refused"></a>

### `ster.tune.environment.environment-refused`

- **What failed:** asking the environment {url} for its answer to the conversation so far
- **Cause:** the environment {url} answered HTTP {status}, which says the request itself is wrong: it takes another body than an object of `messages` or another address
- **Observed state shown:** HTTP {status}; STER_REWARD_BEARER {bearer}; the environment's body: {body}
- **Fix:** name in --environment the address that takes an object of `messages`; the environment's body says what it expected
- **Code:** `refused`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/environment/protocol.sh::an_environment_answering_an_error_status_is_refused`

<a id="ster-tune-environment-environment-unauthorized"></a>

### `ster.tune.environment.environment-unauthorized`

- **What failed:** asking the environment {url} for its answer to the conversation so far
- **Cause:** the environment {url} answered HTTP {status}: it does not accept the bearer token sent, or wants one and none was sent
- **Observed state shown:** HTTP {status}; STER_REWARD_BEARER {bearer}; the environment's body: {body}
- **Fix:** set STER_REWARD_BEARER to a token the environment at {url} accepts, then run again
- **Code:** `auth`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/environment/protocol.sh::an_environment_refusing_the_bearer_is_refused`

<a id="ster-tune-environment-environment-limited"></a>

### `ster.tune.environment.environment-limited`

- **What failed:** asking the environment {url} for its answer to the conversation so far
- **Cause:** the environment {url} answered HTTP 429: it limits how often it is asked, and this run passed the limit
- **Observed state shown:** HTTP {status}; the environment's body: {body}
- **Fix:** run again after a while, or play fewer conversations per prompt (--group)
- **Code:** `rate_limit`, exit 69; retrying unchanged can help
- **Test:** `tests/tuning/environment/protocol.sh::an_environment_limiting_requests_is_refused`

<a id="ster-tune-environment-environment-failing"></a>

### `ster.tune.environment.environment-failing`

- **What failed:** asking the environment {url} for its answer to the conversation so far
- **Cause:** the environment {url} answered HTTP {status}: it failed on its side, so the request was right and the environment could not answer it
- **Observed state shown:** HTTP {status}; the environment's body: {body}
- **Fix:** run again once the environment at {url} serves; its own log says why it failed
- **Code:** `infra_down`, exit 69; retrying unchanged can help
- **Test:** `tests/tuning/environment/protocol.sh::an_environment_failing_on_its_side_is_refused`

<a id="ster-tune-environment-environment-answer-unreadable"></a>

### `ster.tune.environment.environment-answer-unreadable`

- **What failed:** reading the environment's answer from {url}
- **Cause:** the answer could not be read whole: the connection broke off midway, or its body does not decode as the Content-Encoding the environment declared
- **Observed state shown:** url: {url}; error kind {kind}; the client answered: {error}
- **Fix:** run again; when it repeats, check that the environment at {url} finishes its answers and encodes them as its Content-Encoding header says
- **Code:** `infra_down`, exit 69; retrying unchanged can help
- **Test:** `tests/tuning/environment/protocol.sh::an_environment_answer_that_does_not_decode_is_refused`

<a id="ster-tune-environment-environment-not-text"></a>

### `ster.tune.environment.environment-not-text`

- **What failed:** reading the environment's answer from {url}
- **Cause:** the environment {url} answered bytes that are not UTF-8 text, and its answer is read from a JSON document
- **Observed state shown:** url: {url}; reading the answer as UTF-8: {error}
- **Fix:** name an environment in --environment that answers a JSON document
- **Code:** `refused`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/environment/protocol.sh::an_environment_answer_that_is_not_text_is_refused`

<a id="ster-tune-environment-environment-not-json"></a>

### `ster.tune.environment.environment-not-json`

- **What failed:** reading the environment's answer from {url}
- **Cause:** the environment {url} answered text that is not JSON, and its answer is read from a JSON document
- **Observed state shown:** answer ({size} bytes): {body}; the JSON reader stopped at line {line}, column {column}: {error}
- **Fix:** name an environment in --environment that answers a JSON document
- **Code:** `refused`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/environment/protocol.sh::an_environment_answer_that_is_not_json_is_refused`

<a id="ster-tune-environment-environment-answer-malformed"></a>

### `ster.tune.environment.environment-answer-malformed`

- **What failed:** reading the environment's answer to assistant turn {turn} from {url}
- **Cause:** the environment {url} answered without {field}
- **Observed state shown:** answer: {body}
- **Fix:** have the environment answer a JSON object holding observation, the next user turn as text or null; done, true or false; and reward, the number the turn it just saw earned
- **Code:** `refused`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/environment/protocol.sh::an_environment_answer_of_another_shape_is_refused`

<a id="ster-tune-environment-environment-reward-absent"></a>

### `ster.tune.environment.environment-reward-absent`

- **What failed:** reading the environment's answer to assistant turn {turn} from {url}
- **Cause:** the environment {url} answered without a number at /reward, and a reward that is missing is not zero
- **Observed state shown:** answer: {body}
- **Fix:** have the environment answer the reward the turn it just saw earned as a JSON number at /reward
- **Code:** `refused`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/environment/protocol.sh::an_environment_answer_without_a_reward_is_refused`

<a id="ster-tune-environment-environment-observation-absent"></a>

### `ster.tune.environment.environment-observation-absent`

- **What failed:** reading the environment's answer to assistant turn {turn} from {url}
- **Cause:** the environment {url} answered that the conversation goes on (done false) with no observation, so there is no user turn to continue it with
- **Observed state shown:** turn {turn} of at most {turns}; answer: {body}
- **Fix:** have the environment answer the next user turn as text at /observation whenever done is false, or done true to end the conversation
- **Code:** `refused`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/environment/protocol.sh::an_environment_going_on_without_an_observation_is_refused`

## `ster.converse`

read the prompt set, load the model (with its adapter) and the simulated user or reach the environment, and write each conversation they play as one JSON line

Started through: `ster converse`. Uses: `ster.prompts`, `ster.model.load`, `ster.tune.rollout`, `ster.tune.environment`, `ster.file`. Failure catalogue `ster.converse`: 1 declared cause(s) of its own.

<a id="ster-converse-turns-few"></a>

### `ster.converse.turns-few`

- **What failed:** playing conversations of --turns {turns} with the simulated user {user}
- **Cause:** a conversation with a simulated user needs --turns of at least 2; one turn is ster generate, since the user answers only after the model's first turn
- **Observed state shown:** --turns {turns}
- **Fix:** give --turns 2 or more, or answer each prompt once with ster generate --prompts
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/runs/objectives.sh::a_conversation_of_one_turn_is_refused`

## `ster.tune.strength`

measure how far each named strength moves the model's log-probability of every pair's positive side over its negative side, and choose the one that orders the most pairs; with neutral prompts, measure each strength's divergence from the unsteered model on their unsteered continuations

Started through: `ster vector evaluate --strengths`, `ster request vector/evaluate`. Uses: `ster.tune.run`. Failure catalogue `ster.tune.strength`: 6 declared cause(s) of its own.

<a id="ster-tune-strength-strengths-none"></a>

### `ster.tune.strength.strengths-none`

- **What failed:** choosing the strength to add the steering artifact at
- **Cause:** strength selection needs at least one strength to measure
- **Observed state shown:** strengths: []; --batch-size {batch}; --max-sequence {max_sequence}
- **Fix:** name the strengths to measure, comma-separated, such as --strengths 0.5,1,2
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/scales/strength.sh::no_strength_is_refused`

<a id="ster-tune-strength-strength-not-finite"></a>

### `ster.tune.strength.strength-not-finite`

- **What failed:** choosing the strength to add the steering artifact at
- **Cause:** strength selection needs finite strengths, not {strength}
- **Observed state shown:** --strengths {strengths}
- **Fix:** give --strengths finite numbers only, such as 0.5,1,2
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/scales/strength.sh::a_strength_that_is_not_finite_is_refused`

<a id="ster-tune-strength-setting-missing"></a>

### `ster.tune.strength.setting-missing`

- **What failed:** choosing the strength to add the steering artifact at
- **Cause:** --strengths needs --{flag}; Ster assumes none
- **Observed state shown:** --strengths given without --{flag}
- **Fix:** give --{flag} beside --strengths
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/scales/strength.sh::strengths_without_a_batch_are_refused`

<a id="ster-tune-strength-setting-zero"></a>

### `ster.tune.strength.setting-zero`

- **What failed:** choosing the strength to add the steering artifact at
- **Cause:** strength selection requires {name} of at least one
- **Observed state shown:** --{flag} 0
- **Fix:** give --{flag} at least 1
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/scales/strength.sh::a_batch_of_zero_is_refused`

<a id="ster-tune-strength-neutral-unpaired"></a>

### `ster.tune.strength.neutral-unpaired`

- **What failed:** measuring what each strength does to neutral text
- **Cause:** --neutral and --neutral-tokens go together: the prompts continued and how many tokens each continuation holds; Ster assumes neither
- **Observed state shown:** {given} given without {missing}
- **Fix:** give both --neutral and --neutral-tokens, or neither
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/steering/side-effects.sh::neutral_prompts_without_a_length_are_refused`

<a id="ster-tune-strength-neutral-nothing"></a>

### `ster.tune.strength.neutral-nothing`

- **What failed:** measuring what each strength does to neutral text
- **Cause:** the model ended every neutral prompt's continuation before its first token, so there is no continuation to measure a strength on
- **Observed state shown:** {prompts} neutral prompts, each continued by 0 tokens
- **Fix:** give neutral prompts the model continues, such as the beginnings of ordinary sentences
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/steering/side-effects.sh::neutral_prompts_the_model_does_not_continue_are_refused`

## `ster.tune.fit`

fit a trained artifact to the safetensors checkpoint it names: its kind, model, width, layers, and the tensor of every projection it rewrites

Started through: run only by the functionalities that use it. Uses: `ster.model.load`. Failure catalogue `ster.tune.fit`: 15 declared cause(s) of its own.

<a id="ster-tune-fit-reward-unmergeable"></a>

### `ster.tune.fit.reward-unmergeable`

- **What failed:** merging adapter {path}
- **Cause:** the artifact is a {kind} model, not a generation adapter: a merge folds an adapter's low-rank updates into the base and writes no head, so the merged model would drop the head the reward model was trained to score with
- **Observed state shown:** kind: {kind}; model: {model}
- **Fix:** name an artifact ster tune sft, dpo, grpo or decide wrote; `ster tune inspect {path}` prints an artifact's kind
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/scales/rewrite.sh::a_reward_model_is_refused_by_merge`

<a id="ster-tune-fit-reward-unexportable"></a>

### `ster.tune.fit.reward-unexportable`

- **What failed:** exporting adapter {path}
- **Cause:** the artifact is a {kind} model, not a generation adapter: a PEFT adapter directory holds low-rank updates only and has no place for the reward model's head
- **Observed state shown:** kind: {kind}; model: {model}
- **Fix:** export an artifact ster tune sft, dpo, grpo or decide wrote; `ster tune inspect {path}` prints an artifact's kind
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/scales/rewrite.sh::a_reward_model_is_refused_by_export`

<a id="ster-tune-fit-model-other"></a>

### `ster.tune.fit.model-other`

- **What failed:** {step} artifact {path}
- **Cause:** the artifact was trained for model {trained}, current model is {model}
- **Observed state shown:** trained for: {trained}
- **Fix:** name the model the artifact was trained for with --model {trained}
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/scales/rewrite.sh::an_artifact_for_another_model_is_refused`

<a id="ster-tune-fit-gguf-unmergeable"></a>

### `ster.tune.fit.gguf-unmergeable`

- **What failed:** merging artifact {path}
- **Cause:** {model} is a GGUF checkpoint, and an adapter is merged into safetensors weights only: a GGUF base holds quantized tensors, and writing them back dequantized would publish a model of another size and precision under the base's name
- **Observed state shown:** {model}: a .gguf file
- **Fix:** run the adapter on it unmerged (`ster generate --model {model} --adapter {path} --prompt …`), or merge into the base model's safetensors release
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/scales/rewrite.sh::a_gguf_checkpoint_is_refused_by_merge`

<a id="ster-tune-fit-gguf-unexportable"></a>

### `ster.tune.fit.gguf-unexportable`

- **What failed:** exporting artifact {path}
- **Cause:** {model} is a GGUF checkpoint, and a PEFT adapter names the modules of the base model's safetensors release, which a GGUF file's tensor names are not
- **Observed state shown:** {model}: a .gguf file
- **Fix:** export against the base model's safetensors release (`ster tune export --model <release> --adapter {path} --format peft --output <directory>`)
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/scales/rewrite.sh::a_gguf_checkpoint_is_refused_by_export`

<a id="ster-tune-fit-gguf-unablatable"></a>

### `ster.tune.fit.gguf-unablatable`

- **What failed:** ablating artifact {path}
- **Cause:** {model} is a GGUF checkpoint, and a direction is projected out of safetensors weights only: a GGUF file holds quantized tensors Ster does not write back
- **Observed state shown:** {model}: a .gguf file
- **Fix:** ablate the base model's safetensors release (`ster vector ablate --model <release> --vector {path} --strength <share> --output <directory>`)
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/scales/rewrite.sh::a_gguf_checkpoint_is_refused_by_ablate`

<a id="ster-tune-fit-width-other"></a>

### `ster.tune.fit.width-other`

- **What failed:** {step} artifact {path}
- **Cause:** artifact width {trained} does not match model width {width}
- **Observed state shown:** hidden_size: {width}
- **Fix:** name the model the artifact was trained for; an artifact fits only the width it was trained at
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/scales/rewrite.sh::an_artifact_of_another_width_is_refused`

<a id="ster-tune-fit-layer-past"></a>

### `ster.tune.fit.layer-past`

- **What failed:** {step} artifact {path}
- **Cause:** layer {layer} is outside the model's {layers} layers
- **Observed state shown:** artifact layers: {artifact_layers}
- **Fix:** name the model the artifact was trained for; its layers run from 0 to {last}
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/scales/rewrite.sh::an_artifact_past_the_model_layers_is_refused`

<a id="ster-tune-fit-projection-absent"></a>

### `ster.tune.fit.projection-absent`

- **What failed:** {step} the {target} projection of layer {layer}
- **Cause:** this model has no single {target} projection at layer {layer}: its family keeps that weight in experts, in a state-space or linear-attention mixer, or in no one tensor, so there is none to rewrite
- **Observed state shown:** model: {model}; artifact: {path}
- **Fix:** use the artifact at run time on this model (`ster generate --model {model}` with it), since a family without a {target} projection has none to rewrite
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/families/rewrite.sh::a_layer_without_the_projection_is_refused`

<a id="ster-tune-fit-fused-unexportable"></a>

### `ster.tune.fit.fused-unexportable`

- **What failed:** exporting the {target} projection of layer {layer}
- **Cause:** this model stores the {target} projection fused with others in one tensor, and PEFT has no module of its own for one part of a fused tensor
- **Observed state shown:** tensor: {tensor}
- **Fix:** merge the adapter with `ster tune merge --model {model} --adapter {path}` instead, which writes the update into the rows the projection owns
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/families/rewrite.sh::a_fused_projection_is_refused_for_export`

<a id="ster-tune-fit-transposed-unexportable"></a>

### `ster.tune.fit.transposed-unexportable`

- **What failed:** exporting the {target} projection of layer {layer}
- **Cause:** this model stores the {target} projection transposed (GPT-2's Conv1D), and a PEFT LoRA module's factors are laid out for a Linear weight, so PEFT would apply them to the wrong axes
- **Observed state shown:** tensor: {tensor}
- **Fix:** merge the adapter with `ster tune merge --model {model} --adapter {path}` instead
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/families/rewrite.sh::a_transposed_projection_is_refused_for_export`

<a id="ster-tune-fit-fused-unablatable"></a>

### `ster.tune.fit.fused-unablatable`

- **What failed:** ablating the {target} projection of layer {layer}
- **Cause:** this model stores the {target} projection fused with others in one tensor, and an ablation rewrites each projection's whole tensor: Ster does not rewrite one part of a fused tensor
- **Observed state shown:** tensor: {tensor}
- **Fix:** ablate a checkpoint of a family that stores each projection as its own tensor, or steer at run time with `ster generate --model {model} --vector {path}`
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/scales/rewrite.sh::a_fused_projection_is_refused_for_ablation`

<a id="ster-tune-fit-tensor-missing"></a>

### `ster.tune.fit.tensor-missing`

- **What failed:** {step} the {target} projection of layer {layer}
- **Cause:** {holder} holds no tensor {name}
- **Observed state shown:** {holder}: {count} tensors
- **Fix:** name the checkpoint and the artifact that belong together: `ster tune inspect` prints the artifact's tensors
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/scales/rewrite.sh::a_checkpoint_without_the_projection_is_refused`

<a id="ster-tune-fit-update-unfit"></a>

### `ster.tune.fit.update-unfit`

- **What failed:** {step} the {target} projection of layer {layer}
- **Cause:** the update the artifact carries has another shape than {name} as the checkpoint stores it: the artifact was trained on another model or width
- **Observed state shown:** {name}: {shape} in {path}; Candle answered: {error}
- **Fix:** name the checkpoint the artifact was trained on; `ster tune inspect` prints the model and the shapes the artifact holds
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/scales/rewrite.sh::an_update_that_does_not_fit_is_refused`

<a id="ster-tune-fit-update-uncomputed"></a>

### `ster.tune.fit.update-uncomputed`

- **What failed:** {step} the {target} projection of layer {layer}
- **Cause:** the shapes fit, and the device did not compute the update into {name}: it has no memory left for the dense update, or does not compute in the weight's dtype
- **Observed state shown:** {name}: {shape}, stored in the checkpoint of {model}; the device answered: {error}
- **Fix:** store {name} in a dtype Candle computes in (f32, f16 or bf16) and run again; on a machine out of memory, free host memory first
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/scales/rewrite.sh::an_update_the_device_does_not_compute_is_refused`

## `ster.tune.write`

read every tensor of a safetensors checkpoint and write the rewritten tensors beside copies of its config, tokenizer and chat template

Started through: run only by the functionalities that use it. Uses: `ster.file`. Failure catalogue `ster.tune.write`: 1 declared cause(s) of its own.

<a id="ster-tune-write-tensor-twice"></a>

### `ster.tune.write.tensor-twice`

- **What failed:** reading the weights of {model}
- **Cause:** model weight {name} appears in more than one weight file, so which one the checkpoint means is unknown
- **Observed state shown:** {name} in {path} and an earlier shard
- **Fix:** use a checkpoint whose shards hold each tensor once, as model.safetensors.index.json lists them
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/scales/rewrite.sh::a_tensor_in_two_shards_is_refused`

## `ster.tune.merge`

fold a LoRA adapter into its base's safetensors weights and write a standalone checkpoint

Started through: `ster tune merge`, `ster request tune/merge`. Uses: `ster.tune.fit`, `ster.tune.write`. Failure catalogue `ster.tune.merge`: 0 declared cause(s) of its own.

## `ster.tune.export`

write a LoRA adapter as a PEFT adapter directory for vLLM and peft, beside its base's tokenizer

Started through: `ster tune export`, `ster request tune/export`. Uses: `ster.tune.fit`, `ster.tune.write`. Failure catalogue `ster.tune.export`: 0 declared cause(s) of its own.

## `ster.tune.import`

read a PEFT LoRA adapter directory (adapter_config.json and adapter_model.safetensors, rsLoRA and DoRA included) and write it as the Ster adapter of the base it adapts, its pairs named after the projections they sit on

Started through: `ster tune import`, `ster request tune/import`. Uses: `ster.file`, `ster.tune.fit`, `ster.lora.artifact`. Failure catalogue `ster.tune.import`: 5 declared cause(s) of its own.

<a id="ster-tune-import-gguf-unimportable"></a>

### `ster.tune.import.gguf-unimportable`

- **What failed:** importing the PEFT adapter at {path}
- **Cause:** {model} is a GGUF checkpoint, and a PEFT adapter names the modules of the base model's safetensors release, which a GGUF file's tensor names are not
- **Observed state shown:** {model}: a .gguf file
- **Fix:** import against the base model's safetensors release (`ster tune import --model <release> --peft {path} --output <adapter>`)
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/export/import.sh::a_gguf_base_is_refused`

<a id="ster-tune-import-config-field"></a>

### `ster.tune.import.config-field`

- **What failed:** importing the PEFT adapter at {path}
- **Cause:** its adapter_config.json {state} {field}, which says {meaning}
- **Observed state shown:** {field}: {value}
- **Fix:** import an adapter_config.json PEFT wrote, unedited
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/export/import.sh::a_config_without_its_rank_is_refused`

<a id="ster-tune-import-peft-unsupported"></a>

### `ster.tune.import.peft-unsupported`

- **What failed:** importing the PEFT adapter at {path}
- **Cause:** its adapter_config.json states {field} {value}, and a Ster adapter {why}
- **Observed state shown:** {field}: {value}
- **Fix:** import a LoRA adapter trained without it, or merge this one into its base with peft and load the merged checkpoint
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/export/import.sh::a_setting_a_ster_adapter_cannot_carry_is_refused`

<a id="ster-tune-import-weights-unplaced"></a>

### `ster.tune.import.weights-unplaced`

- **What failed:** importing the PEFT adapter at {path}
- **Cause:** its weights hold {name}, which adapts no projection of {model} a LoRA pair can sit on
- **Observed state shown:** {name}; {count} adapter tensors in all
- **Fix:** import against the base model the adapter was trained for (its adapter_config.json names it as base_model_name_or_path)
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/export/import.sh::a_tensor_of_another_model_is_refused`

<a id="ster-tune-import-sites-uneven"></a>

### `ster.tune.import.sites-uneven`

- **What failed:** importing the PEFT adapter at {path}
- **Cause:** it adapts {targets} at layers {layers}, but {target} of layer {layer} carries no pair, and a Ster adapter holds one on every target of every layer it names
- **Observed state shown:** {sites} adapted projections of the {expected} its targets and layers span
- **Fix:** import an adapter trained on the same targets at every layer it adapts
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/export/import.sh::pairs_missing_from_a_layer_are_refused`

## `ster.tune.ablate`

rewrite a checkpoint's attention-output and MLP-down projections so they no longer write a steering direction, and save it as a standalone checkpoint

Started through: `ster vector ablate`, `ster request vector/ablate`. Uses: `ster.tune.fit`, `ster.tune.write`. Failure catalogue `ster.tune.ablate`: 3 declared cause(s) of its own.

<a id="ster-tune-ablate-ablation-strength"></a>

### `ster.tune.ablate.ablation-strength`

- **What failed:** removing the direction of {path} from {model}
- **Cause:** ablation strength {strength} changes nothing or nothing sensible; it must be a finite, non-zero number
- **Observed state shown:** --strength {strength}
- **Fix:** give --strength a finite, non-zero number: 1 removes the direction's whole component
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/scales/rewrite.sh::an_ablation_strength_of_zero_is_refused`

<a id="ster-tune-ablate-direction-empty"></a>

### `ster.tune.ablate.direction-empty`

- **What failed:** removing the direction at layer {layer} of {path}
- **Cause:** the direction at layer {layer} has length {length}, so there is nothing to remove
- **Observed state shown:** length of layer {layer}: {length}
- **Fix:** train the direction again with ster vector train; a direction of length zero says the pairs did not separate
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/scales/rewrite.sh::a_direction_of_length_zero_is_refused`

<a id="ster-tune-ablate-write-width"></a>

### `ster.tune.ablate.write-width`

- **What failed:** removing the direction at layer {layer} of {path}
- **Cause:** {name} writes {outputs} outputs where the residual stream is {width} wide
- **Observed state shown:** {name}: {outputs} outputs
- **Fix:** name the checkpoint the direction was trained on; its residual-stream writes are as wide as its hidden_size
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/scales/rewrite.sh::a_write_of_another_width_is_refused`

## `ster.tune.sft`

train LoRA adapters on prompt and completion examples, the loss taken over each completion only

Started through: `ster tune sft`, `ster request tune/sft`. Uses: `ster.lora.spec`, `ster.tune.settings`, `ster.tune.examples`, `ster.model.load`, `ster.tune.run`, `ster.tune.resume`, `ster.tune.save`, `ster.tune.ranks`, `ster.tune.full`, `ster.lora.artifact`. Failure catalogue `ster.tune.sft`: 0 declared cause(s) of its own.

## `ster.tune.distill`

answer each example's prompt with the model steered by the named vectors, write those answers as a set of examples, and train LoRA adapters on it so the unsteered model with them answers as the steered one did

Started through: `ster tune distill`, `ster request tune/distill`. Uses: `ster.lora.spec`, `ster.tune.settings`, `ster.tune.examples`, `ster.model.load`, `ster.runtime.steer`, `ster.tune.run`, `ster.tune.resume`, `ster.tune.save`, `ster.tune.ranks`, `ster.tune.full`, `ster.lora.artifact`. Failure catalogue `ster.tune.distill`: 4 declared cause(s) of its own.

<a id="ster-tune-distill-teacher-unsteered"></a>

### `ster.tune.distill.teacher-unsteered`

- **What failed:** distilling a steered model into adapters
- **Cause:** distillation needs a teacher that differs from the student, and without a --vector the teacher is the base model itself, whose answers the adapters would learn to give unchanged
- **Observed state shown:** --vector given 0 times
- **Fix:** give the steering the adapters learn to reproduce, as --vector with its --strength, such as --vector honesty.json --strength 4
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/verbs/distill.sh::distilling_without_a_vector_is_refused`

<a id="ster-tune-distill-distilled-over-source"></a>

### `ster.tune.distill.distilled-over-source`

- **What failed:** distilling a steered model into adapters
- **Cause:** the distilled examples would be written over the examples they are distilled from, which would lose the source's own completions
- **Observed state shown:** --examples {path} and --distilled {path}
- **Fix:** give --distilled a path of its own, such as distilled.json beside the examples
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/verbs/distill.sh::writing_the_distilled_examples_over_their_source_is_refused`

<a id="ster-tune-distill-example-unsupported"></a>

### `ster.tune.distill.example-unsupported`

- **What failed:** distilling a steered model into adapters
- **Cause:** the steered teacher answers each example's prompt, under its system turn when it has one, and example {index} is {form}, which the teacher cannot be asked
- **Observed state shown:** example {index} of {examples}: {form}
- **Fix:** distill from examples of a prompt and a completion without images, or train these examples with ster tune sft
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/verbs/distill.sh::an_example_of_a_conversation_is_refused`

<a id="ster-tune-distill-answer-empty"></a>

### `ster.tune.distill.answer-empty`

- **What failed:** distilling a steered model into adapters
- **Cause:** the steered teacher ended its answer to example {index} before its first token, so there is no answer to train the adapters toward
- **Observed state shown:** {empty} of {examples} answers empty, the first to example {index}
- **Fix:** lower the --strength the teacher is steered at, which pushes it to end its answers at once, or leave out the prompts it does not answer
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/verbs/distill.sh::an_answer_the_teacher_never_gives_is_refused`

## `ster.tune.reft`

learn a low-rank edit of one layer's states (DiReFT) that makes the frozen model write the examples' completions, and apply it at generation

Started through: `ster tune reft`, `ster request tune/reft`. Uses: `ster.tune.examples`. Failure catalogue `ster.tune.reft`: 5 declared cause(s) of its own.

<a id="ster-tune-reft-reft-rank-none"></a>

### `ster.tune.reft.reft-rank-none`

- **What failed:** learning a representation edit
- **Cause:** the edit is rank {rank}, and an edit of rank 0 moves no state
- **Observed state shown:** --rank {rank}
- **Fix:** give --rank at least 1, such as --rank 4
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/tuning/verbs/reft.sh::an_edit_of_no_rank_is_refused`

<a id="ster-tune-reft-reft-images-unread"></a>

### `ster.tune.reft.reft-images-unread`

- **What failed:** learning a representation edit from {path}
- **Cause:** example {index} shows {count} images, and a representation edit is learned on text examples alone
- **Observed state shown:** example {index}: {count} images
- **Fix:** learn the edit on examples without images, or train adapters with ster tune sft on these
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/verbs/reft.sh::an_example_with_images_is_refused`

<a id="ster-tune-reft-reft-nothing-fits"></a>

### `ster.tune.reft.reft-nothing-fits`

- **What failed:** learning a representation edit from {path}
- **Cause:** every one of its {count} examples is longer than --max-sequence {max} tokens, so no step has an example to learn from
- **Observed state shown:** {count} examples, the shortest {shortest} tokens; --max-sequence {max}
- **Fix:** raise --max-sequence to at least {shortest}, or give shorter examples
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/verbs/reft.sh::examples_that_all_run_long_are_refused`

<a id="ster-tune-reft-intervention-malformed"></a>

### `ster.tune.reft.intervention-malformed`

- **What failed:** reading the intervention {path}
- **Cause:** {what}
- **Observed state shown:** {path}: rank {rank}, hidden size {hidden}
- **Fix:** give an intervention written by ster tune reft, unedited
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/verbs/reft.sh::an_intervention_that_is_not_one_is_refused`

<a id="ster-tune-reft-intervention-foreign"></a>

### `ster.tune.reft.intervention-foreign`

- **What failed:** applying the intervention {path} to {model}
- **Cause:** it was learned on {trained} ({hidden} wide, layer {layer}), and {model} is {width} wide with {layers} layers, so it edits states it never read
- **Observed state shown:** intervention: {trained}, {hidden} wide, layer {layer}; model: {model}, {width} wide, {layers} layers
- **Fix:** apply an intervention learned on {model}, or learn one with ster tune reft --model {model}
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/verbs/reft.sh::an_intervention_of_another_model_is_refused`

## `ster.tune.preference`

train on contrastive pairs: LoRA adapters that prefer each positive side (DPO, IPO), one steering vector both ways (BiPO), or a scalar reward head that ranks the two sides

Started through: `ster tune dpo`, `ster tune bipo`, `ster tune reward`, `ster request tune/dpo`, `ster request tune/bipo`, `ster request tune/reward`. Uses: `ster.lora.spec`, `ster.tune.settings`, `ster.tune.objective`, `ster.workspace.active`, `ster.pairs.file`, `ster.model.load`, `ster.tune.run`, `ster.tune.resume`, `ster.tune.save`, `ster.tune.ranks`, `ster.tune.full`, `ster.lora.artifact`. Failure catalogue `ster.tune.preference`: 0 declared cause(s) of its own.

## `ster.tune.grpo`

optimize LoRA adapters against a reward, each prompt's sampled group its own baseline

Started through: `ster tune grpo`, `ster request tune/grpo`. Uses: `ster.lora.spec`, `ster.tune.settings`, `ster.tune.objective`, `ster.tune.update`, `ster.tune.reward`, `ster.prompts`, `ster.model.load`, `ster.tune.rollout`, `ster.tune.run`, `ster.tune.resume`, `ster.tune.save`, `ster.tune.ranks`, `ster.tune.full`, `ster.lora.artifact`, `ster.tune.environment`. Failure catalogue `ster.tune.grpo`: 0 declared cause(s) of its own.

## `ster.tune.decide`

train LoRA adapters to answer typed decisions with calibrated probabilities, every option order of each labelled question one row

Started through: `ster tune decide`, `ster request tune/decide`. Uses: `ster.lora.spec`, `ster.tune.settings`, `ster.decide.examples`, `ster.model.load`, `ster.tune.run`, `ster.tune.resume`, `ster.tune.save`, `ster.tune.ranks`, `ster.tune.full`, `ster.lora.artifact`. Failure catalogue `ster.tune.decide`: 0 declared cause(s) of its own.

## `ster.tune.evaluate`

score a checkpoint, with or without an adapter, on held-out examples: loss and perplexity over each completion, nothing trained or written

Started through: `ster tune evaluate`, `ster request tune/evaluate`. Uses: `ster.tune.settings`, `ster.tune.examples`, `ster.model.load`, `ster.tune.run`. Failure catalogue `ster.tune.evaluate`: 0 declared cause(s) of its own.
