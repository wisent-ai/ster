# Reading, steering and fine-tuning open-weight models

## Behaviour
A researcher or product team gives an open-weight model a trait: a readable direction in its hidden states, steering at generation, or fine-tuned weights. A tuning run that stops loses at most half an hour: it checkpoints by default, its checkpoints leave the host, and a whole checkpoint resumes on any mesh. Written from `src/cli/tune/durable.rs`, `src/tune/checkpoint/mod.rs`, `src/tune/checkpoint/resume.rs`, `src/tune/checkpoint/save.rs` and `src/tune/checkpoint/offsite.rs` on 2026-11-29.

## Participants
- the researcher: starts and resumes `ster tune` runs.
- Stado: the object store a run's checkpoints are sent to and fetched from.
- the ranks of a shared run: rank 0 writes and sends whole checkpoints.

## Transitions
### checkpoint
From `training` to `checkpointed` after the step a cadence names.
- outcome `by-steps`: `--checkpoint DIR --checkpoint-every N`; cause `success`; test `tests/tuning/runs/checkpoint.sh::a_checkpoint_directory_under_a_file_is_refused`
- outcome `by-working-time`: no flags, 30 minutes of work past the last checkpoint (no test yet: no test runs 30 minutes); cause `success`; test `debt`
- outcome `none`: `--no-checkpoint` (no test yet: no test asks that nothing is written); cause `success`; test `debt`
- outcome `sent`: the checkpoint latest names reaches `stado://ster/runs/<id>/`; cause `success`; test `tests/tuning/runs/checkpoint.sh::a_resume_this_host_does_not_hold_is_fetched`
- outcome `unsent`: Stado did not take it; said, the run goes on (no test yet: no test refuses the send); cause `success`; test `debt`

### resume
From `stopped` to `training` when `--resume DIR` reads DIR's newest checkpoint.
- outcome `resumed`: DIR's newest checkpoint is on this host and training continues from it; cause `success`; test `tests/tuning/runs/checkpoint.sh::a_resume_this_host_does_not_hold_is_fetched`
- outcome `fetched`: DIR not on this host, fetched from Stado; cause `success`; test `tests/tuning/runs/checkpoint.sh::a_resume_this_host_does_not_hold_is_fetched`
- outcome `unfetched`: Stado could not answer; cause `checkpoint-unfetched`; test `tests/tuning/runs/checkpoint.sh::a_resume_this_host_does_not_hold_is_fetched`
- outcome `foreign-run`: model, data, objective or options differ; cause `foreign-run`; test `tests/tuning/runs/checkpoint.sh::a_checkpoint_of_another_run_is_refused`
- outcome `other-mesh`: a whole checkpoint on another world size or split resumes (no test yet: no test resumes across meshes); cause `success`; test `debt`

### chat.template

From `asked` to `done` when a command reaches the step `ster.chat.template` declares, to read a checkpoint's chat template from chat_template.jinja or its tokenizer config, compile it, and render turns through it when the run applies it; or to `refused`, naming its declared cause, when it cannot.

- outcome `chat.template-done`: done as `ster.chat.template` declares: read a checkpoint's chat template from chat_template.jinja or its tokenizer config, compile it, and render turns through it when the run applies it; cause `success`; test `tests/chat/template.sh`
- outcome `turns-unstable`: cutting a conversation into its assistant turns is refused, since the template renders assistant turn <turn> differently once later turns follow it, so its tokens cannot be cut out of the whole conversation; cause `turns-unstable`; test `tests/chat/template.sh::a_template_that_rewrites_earlier_turns_is_refused`
- outcome `reasoning-loss-unknown`: reading the reasoning loss is refused, since unknown reasoning loss <value>; expected keep or mask; cause `reasoning-loss-unknown`; test `tests/chat/template.sh::an_unknown_reasoning_loss_is_refused`

### tune.ranks

From `asked` to `done` when a command reaches the step `ster.tune.ranks` declares, to join a run's ranks at the rendezvous rank 0 listens at, link them into a ring, average each step's gradients around it and share the weights each rank updates, every rank failing with the rank that failed named; or to `refused`, naming its declared cause, when it cannot.

- outcome `tune.ranks-done`: done as `ster.tune.ranks` declares: join a run's ranks at the rendezvous rank 0 listens at, link them into a ring, average each step's gradients around it and share the weights each rank updates, every rank failing with the rank that failed named; cause `success`; test `debt`
- outcome `collective-failed`: <phase> over NCCL as rank <rank> of <world> is refused, since NCCL refused the collective on this rank's CUDA device; cause `collective-failed`; test `debt`

### cert.clamp

From `asked` to `done` when a command reaches the step `ster.cert.clamp` declares, to read the concept policy and its vectors before any weight, clamp the hidden state at each policy layer to every concept's threshold at every position of every forward pass of the generation, hash the model's weights, the prompt and the generated response, and write the wisent.inference-receipt.v1 receipt with its verdict (pass, steered_pass when a clamp ran, or refused when a concept stays above its threshold) and canonical SHA-256; or to `refused`, naming its declared cause, when it cannot.

- outcome `cert.clamp-done`: done as `ster.cert.clamp` declares: read the concept policy and its vectors before any weight, clamp the hidden state at each policy layer to every concept's threshold at every position of every forward pass of the generation, hash the model's weights, the prompt and the generated response, and write the wisent.inference-receipt.v1 receipt with its verdict (pass, steered_pass when a clamp ran, or refused when a concept stays above its threshold) and canonical SHA-256; cause `success`; test `debt`
- outcome `cert-weights-none`: hashing the model weights in <path> is refused, since the directory holds no .safetensors file, so no weights of the model are there to name it by; cause `cert-weights-none`; test `tests/cert/cli.sh::weights_that_hold_no_safetensors_are_refused`
- outcome `cert-policy-missing`: reading concept policy <path> is refused, since no file is there: nothing at <path> is the concept policy named; cause `cert-policy-missing`; test `tests/cert/cli.sh::a_policy_that_is_missing_empty_or_names_a_concept_twice_is_refused`
- outcome `cert-policy-empty`: checking concept policy <path> is refused, since the policy lists no concept, so a receipt of it would certify nothing; cause `cert-policy-empty`; test `tests/cert/cli.sh::a_policy_that_is_missing_empty_or_names_a_concept_twice_is_refused`
- outcome `cert-policy-duplicate`: checking concept policy <path> is refused, since concept <concept> is listed twice at layer <layer>, so the receipt would name two bounds for one projection; cause `cert-policy-duplicate`; test `tests/cert/cli.sh::a_policy_that_is_missing_empty_or_names_a_concept_twice_is_refused`
- outcome `cert-vector-layer-absent`: reading the vector of concept <concept> from <path> is refused, since the steering artifact holds no vector for layer <layer>, the layer the policy reads <concept> at; cause `cert-vector-layer-absent`; test `tests/cert/cli.sh::a_vector_absent_empty_or_of_another_width_is_refused`
- outcome `cert-vector-zero`: projecting the hidden state at layer <layer> onto the vector of <concept> is refused, since the vector has zero length, so no projection onto it exists to bound or clamp; cause `cert-vector-zero`; test `tests/cert/cli.sh::a_vector_absent_empty_or_of_another_width_is_refused`
- outcome `cert-width-mismatch`: projecting the hidden state at layer <layer> onto the vector of <concept> is refused, since the hidden state and the vector differ in width, so they come from two models; cause `cert-width-mismatch`; test `tests/cert/cli.sh::a_vector_absent_empty_or_of_another_width_is_refused`
- outcome `cert-state-not-finite`: reading the hidden state at layer <layer> is refused, since value <position> of the state is not a finite number, so no projection of it is a number; cause `cert-state-not-finite`; test `debt`
- outcome `cert-kernel-incomplete`: taking the prawda proof of concept_projection_clamp_v1 is refused, since <why>; cause `cert-kernel-incomplete`; test `debt`
- outcome `cert-verdict-refused`: certifying <response> is refused, since <count> concept(s) are above their threshold: <concepts>; cause `cert-verdict-refused`; test `tests/cert/cli.sh::a_concept_above_its_threshold_is_refused_and_still_written`
- outcome `cert-clamp-precision`: clamping the hidden states of a generation at --precision <precision> is refused, since the clamped state is written back into the residual stream at <precision>, which keeps <bits> significant bits of each value, so the projection the model carries on can land farther from the threshold than the 1e-5 margin a receipt's bound is checked to; cause `cert-clamp-precision`; test `debt`
- outcome `cert-clamp-quantized`: clamping the hidden states of a generation at --precision <precision> is refused, since --precision <precision> computes every state with the projections' weights quantized, and a receipt names the checkpoint's own weights, so the states it certifies are not the ones the named weights compute; cause `cert-clamp-quantized`; test `debt`

### cert.emit

From `asked` to `done` when `ster cert emit` runs to hash the model's weights, the prompt and the response, measure the projection of the prompt's hidden state at each policy layer onto its concept vector against its threshold, and write the wisent.inference-receipt.v1 receipt with its verdict (pass, or refused when a concept is above its threshold) and canonical SHA-256; or to `refused`, naming its declared cause, when it cannot.

- outcome `cert.emit-done`: done as `ster.cert.emit` declares: hash the model's weights, the prompt and the response, measure the projection of the prompt's hidden state at each policy layer onto its concept vector against its threshold, and write the wisent.inference-receipt.v1 receipt with its verdict (pass, or refused when a concept is above its threshold) and canonical SHA-256; cause `success`; test `tests/cert/cli.sh::a_concept_within_its_threshold_passes_and_the_receipt_names_what_was_measured`
- outcome `cert-activations-missing`: reading activations <path> is refused, since no file is there: nothing at <path> is the activations file named; cause `cert-activations-missing`; test `tests/cert/cli.sh::activations_that_are_missing_or_hold_no_state_of_the_prompt_are_refused`
- outcome `cert-activations-model`: reading activations <path> is refused, since the activations were read from model <recorded>, and the receipt is for model <model>; cause `cert-activations-model`; test `tests/cert/cli.sh::activations_that_are_missing_or_hold_no_state_of_the_prompt_are_refused`
- outcome `cert-activations-prompt`: finding the hidden states of the prompt in <prompt> among activations <path> is refused, since no record was read from that prompt: none holds exactly its text; cause `cert-activations-prompt`; test `tests/cert/cli.sh::activations_that_are_missing_or_hold_no_state_of_the_prompt_are_refused`
- outcome `cert-activations-layer`: reading the hidden state concept <concept> is measured at is refused, since the prompt's record holds no hidden state for layer <layer>; cause `cert-activations-layer`; test `tests/cert/cli.sh::activations_that_are_missing_or_hold_no_state_of_the_prompt_are_refused`

### cert.verify

From `asked` to `done` when `ster cert verify` runs to recompute a wisent.inference-receipt.v1 receipt's canonical SHA-256 and check its schema, that it carries no prompt or response text, every concept's bound against its numbers, and its verdict; or to `refused`, naming its declared cause, when it cannot.

- outcome `cert.verify-done`: done as `ster.cert.verify` declares: recompute a wisent.inference-receipt.v1 receipt's canonical SHA-256 and check its schema, that it carries no prompt or response text, every concept's bound against its numbers, and its verdict; cause `success`; test `tests/cert/cli.sh::the_written_receipt_verifies`
- outcome `cert-receipt-missing`: reading receipt <path> is refused, since no file is there: nothing at <path> is the receipt named; cause `cert-receipt-missing`; test `tests/cert/cli.sh::a_receipt_that_is_not_there_is_refused_naming_it`
- outcome `cert-receipt-invalid`: verifying receipt <path> is refused, since <count> fault(s): <faults>; cause `cert-receipt-invalid`; test `tests/cert/cli.sh::a_receipt_changed_after_it_was_hashed_is_named`

### model.config

From `asked` to `done` when a command reaches the step `ster.model.config` declares, to read a checkpoint's config (config.json, or Mistral's params.json put in its shape), choose the decoder family its model_type names, and read every setting that decoder needs, refusing one it does not implement; or to `refused`, naming its declared cause, when it cannot.

- outcome `model.config-done`: done as `ster.model.config` declares: read a checkpoint's config (config.json, or Mistral's params.json put in its shape), choose the decoder family its model_type names, and read every setting that decoder needs, refusing one it does not implement; cause `success`; test `tests/models/loading/quantized.sh`
- outcome `quantized-setting`: reading how <path> is quantized is refused, since its <method> quantization_config states <key> <value>, and <expected>; cause `quantized-setting`; test `tests/models/loading/quantized.sh::a_quantization_of_other_bits_is_refused`
- outcome `quantized-tensor`: dequantizing <name> of <path> is refused, since its <part> is <found>, where a <method> weight of this shape stores <expected>; cause `quantized-tensor`; test `tests/models/loading/quantized.sh::a_packed_weight_of_another_shape_is_refused`

### model.adapters

From `asked` to `done` when a command reaches the step `ster.model.adapters` declares, to place LoRA adapters on the projections a model's family stores as one tensor on every layer, refusing a family that holds none and a target it does not store; or to `refused`, naming its declared cause, when it cannot.

- outcome `model.adapters-done`: done as `ster.model.adapters` declares: place LoRA adapters on the projections a model's family stores as one tensor on every layer, refusing a family that holds none and a target it does not store; cause `success`; test `tests/models/loading/quantized.sh`
- outcome `adapters-state-space`: placing LoRA adapters on <model> is refused, since this model's blocks are state-space mixers (Mamba) with no attention or feed-forward projection to adapt; adapters on it sit on the mixers' input and output projections (state_in, state_out) alone; cause `adapters-state-space`; test `tests/models/loading/targets.sh::a_model_that_trains_no_adapters_is_refused`

### pairs.output

From `asked` to `done` when a command reaches the step `ster.pairs.output` declares, to check, before any set is read, that the path a drawn pair set is written to holds no file, so a set already there is never replaced; or to `refused`, naming its declared cause, when it cannot.

- outcome `pairs.output-done`: done as `ster.pairs.output` declares: check, before any set is read, that the path a drawn pair set is written to holds no file, so a set already there is never replaced; cause `success`; test `tests/pairs/draw.sh`
- outcome `output-exists`: choosing --<flag> <path> is refused, since <path> already holds a file, and a drawn pair set is written only where none is; nothing was written; cause `output-exists`; test `tests/pairs/draw.sh::an_output_that_exists_is_refused`

### pairs.split

From `asked` to `done` when `ster pairs split` runs to part a pair set into a training set and a held-out set by a shuffle the seed fixes, each side keeping the set's order, and write both; or to `refused`, naming its declared cause, when it cannot.

- outcome `pairs.split-done`: done as `ster.pairs.split` declares: part a pair set into a training set and a held-out set by a shuffle the seed fixes, each side keeping the set's order, and write both; cause `success`; test `tests/pairs/draw.sh`
- outcome `outputs-same`: choosing where pairs split writes is refused, since --train and --test both name <path>, and the two sides are two files; cause `outputs-same`; test `tests/pairs/draw.sh::one_path_for_both_sides_is_refused`

### pairs.sample

From `asked` to `done` when `ster pairs sample` runs to draw a number of pairs out of a pair set by a shuffle the seed fixes, keeping the set's order, and write them; or to `refused`, naming its declared cause, when it cannot.

- outcome `pairs.sample-done`: done as `ster.pairs.sample` declares: draw a number of pairs out of a pair set by a shuffle the seed fixes, keeping the set's order, and write them; cause `success`; test `tests/pairs/draw.sh`
- outcome `count-outside`: drawing <count> pairs from <path> is refused, since --count <count> is not between 1 and the <total> pair(s) the set holds, and a sample repeats no pair; cause `count-outside`; test `tests/pairs/draw.sh::a_count_past_the_set_is_refused`

### tune.parallel

From `asked` to `done` when a command reaches the step `ster.tune.parallel` declares, to lay the ranks out as data-parallel groups of tensor-parallel ranks, split each projection by columns or rows across a tensor-parallel group, shard it across a data-parallel group, and keep every rank's collectives in step; or to `refused`, naming its declared cause, when it cannot.

- outcome `tune.parallel-done`: done as `ster.tune.parallel` declares: lay the ranks out as data-parallel groups of tensor-parallel ranks, split each projection by columns or rows across a tensor-parallel group, shard it across a data-parallel group, and keep every rank's collectives in step; cause `success`; test `src/distributed/parallel/probe.rs`
- outcome `parallel-unreached`: checking that every split or sharded weight of <model> is read through the projection it is split for is refused, since <count> of the <total> split or sharded projections were not read through it during a forward pass, or the pass's logits were not finite: the decoder reads those weights some other way, and a step would train a weight the decoder does not compute with; cause `parallel-unreached`; test `src/distributed/parallel/probe.rs::a_projection_read_outside_the_split_is_refused`

### tune.remote

From `asked` to `done` when a command reaches the step `ster.tune.remote` declares, to sample rollouts with the current policy on a rollout server and push it every step's weights, and score a frozen reference's log-probabilities on a reference server; or to `refused`, naming its declared cause, when it cannot.

- outcome `tune.remote-done`: done as `ster.tune.remote` declares: sample rollouts with the current policy on a rollout server and push it every step's weights, and score a frozen reference's log-probabilities on a reference server; cause `success`; test `debt`
- outcome `remote-unreachable`: <what> at <url> is refused, since no answer came from the server; cause `remote-unreachable`; test `debt`
- outcome `remote-refused`: <what> at <url> is refused, since the server answered HTTP <status>; cause `remote-refused`; test `debt`
- outcome `remote-answer`: reading the answer to <what> from <url> is refused, since the answer is not <shape>; cause `remote-answer`; test `debt`
- outcome `remote-images`: reading the rollouts of prompt <index> through <url> is refused, since the prompt shows images, and a rollout or reference server is sent token ids alone; cause `remote-images`; test `debt`
- outcome `remote-version`: pushing the weights of step <step> to <url> is refused, since the server answered that it holds version <held>, not the version <step> just sent: another run pushes to the same server; cause `remote-version`; test `debt`

### runtime.device

From `asked` to `done` when a command reaches the step `ster.runtime.device` declares, to read --device and --precision and open the device the weights are mapped on, at the dtype it can multiply in; or to `refused`, naming its declared cause, when it cannot.

- outcome `runtime.device-done`: done as `ster.runtime.device` declares: read --device and --precision and open the device the weights are mapped on, at the dtype it can multiply in; cause `success`; test `tests/runtime/device.sh`
- outcome `ordinal-invalid`: reading the device is refused, since --device <value> names no CUDA device: the ordinal after cuda: is <ordinal>, which is no whole number counted from 0; cause `ordinal-invalid`; test `tests/runtime/device.sh::a_cuda_ordinal_that_is_no_number_is_refused`

### runtime.encode

From `asked` to `done` when a command reaches the step `ster.runtime.encode` declares, to tokenize a prompt, a training example, a preference side, a conversation or an answer label the way this checkpoint expects, through its chat template when the run applies one; or to `refused`, naming its declared cause, when it cannot.

- outcome `runtime.encode-done`: done as `ster.runtime.encode` declares: tokenize a prompt, a training example, a preference side, a conversation or an answer label the way this checkpoint expects, through its chat template when the run applies one; cause `success`; test `tests/runtime/device.sh`
- outcome `token-past-embeddings`: encoding the <what> is refused, since the tokenizer gives <token> the id <id>, past the model's embedding table of <rows> rows: the tokenizer.json is not the one this checkpoint was trained with; cause `token-past-embeddings`; test `tests/runtime/encode.sh::a_token_past_the_embedding_table_is_refused`

### runtime.generate

From `asked` to `done` when a command reaches the step `ster.runtime.generate` declares, to sample a continuation of an encoded prompt within the model's context, with steering artifacts added when given, the logits shaped by top-k, min-p, penalties and biases when asked, and spell the sampled tokens; or to `refused`, naming its declared cause, when it cannot.

- outcome `runtime.generate-done`: done as `ster.runtime.generate` declares: sample a continuation of an encoded prompt within the model's context, with steering artifacts added when given, the logits shaped by top-k, min-p, penalties and biases when asked, and spell the sampled tokens; cause `success`; test `tests/runtime/device.sh`
- outcome `new-tokens-none`: sampling a continuation is refused, since max_new_tokens must be greater than zero, or there is nothing to sample; cause `new-tokens-none`; test `tests/runtime/generate.sh::no_new_token_is_refused`
- outcome `prompt-too-long`: sampling a continuation is refused, since the prompt is <tokens> tokens, and this model's context holds fewer than <context>; cause `prompt-too-long`; test `tests/runtime/generate.sh::a_prompt_past_the_context_is_refused`
- outcome `temperature-unscalable`: sampling a continuation of <model> is refused, since the logits are scaled by 1/temperature in f32, and 1/<temperature> is not a number f32 holds (f32's largest is <largest>), so every scaled logit would be infinite or not a number and no token could be drawn; cause `temperature-unscalable`; test `tests/runtime/generate.sh::a_temperature_past_f32_is_refused`
- outcome `unspellable`: spelling the sampled tokens <tokens> is refused, since the tokenizers library cannot turn the sampled ids back into text: an id lies outside the vocabulary its tokenizer.json holds, or its decoder raised on them; cause `unspellable`; test `tests/runtime/generate.sh::tokens_the_tokenizer_cannot_spell_are_refused`
- outcome `sampling-setting`: sampling a continuation is refused, since <setting> <value> is not <bound>, and the sampler takes no other; cause `sampling-setting`; test `tests/runtime/sampling.sh::a_sampling_setting_out_of_range_is_refused`

### runtime.vectors

From `asked` to `done` when a command reaches the step `ster.runtime.vectors` declares, to pair every --vector with the --strength in its place and read each steering artifact, before any weight is mapped; or to `refused`, naming its declared cause, when it cannot.

- outcome `runtime.vectors-done`: done as `ster.runtime.vectors` declares: pair every --vector with the --strength in its place and read each steering artifact, before any weight is mapped; cause `success`; test `tests/runtime/device.sh`
- outcome `strengths-unpaired`: pairing each --vector with its --strength is refused, since every --vector needs its own --strength, and this run gave <vectors> vector(s) and <strengths> strength(s); Ster assumes no steering scale; cause `strengths-unpaired`; test `tests/runtime/generate.sh::a_vector_without_its_strength_is_refused`

### generate

From `asked` to `done` when `ster generate`, `ster request generate` run to read every steering artifact and the system turn before any weight, load the model with its adapter when one is named, and sample a continuation of each prompt; or to `refused`, naming its declared cause, when it cannot.

- outcome `generate-done`: done as `ster.generate` declares: read every steering artifact and the system turn before any weight, load the model with its adapter when one is named, and sample a continuation of each prompt; cause `success`; test `tests/runtime/device.sh`
- outcome `system-empty`: reading the system turn <path> is refused, since the file holds no text, so there is no system turn to give the model; cause `system-empty`; test `tests/runtime/generate.sh::an_empty_system_turn_is_refused`

### grammar

From `asked` to `done` when a command reaches the step `ster.grammar` declares, to compile a JSON schema or a pattern to an automaton over characters, and at every draw leave only the tokens whose text keeps the answer inside it, an end of sequence only once the answer is whole; or to `refused`, naming its declared cause, when it cannot.

- outcome `grammar-done`: done as `ster.grammar` declares: compile a JSON schema or a pattern to an automaton over characters, and at every draw leave only the tokens whose text keeps the answer inside it, an end of sequence only once the answer is whole; cause `success`; test `tests/runtime/device.sh`
- outcome `pattern-unreadable`: reading the pattern <pattern> is refused, since <why> at character <at>; cause `pattern-unreadable`; test `tests/runtime/grammar.sh::an_unreadable_pattern_is_refused`
- outcome `schema-unsupported`: reading the JSON schema is refused, since <keyword> at <path> <why>; cause `schema-unsupported`; test `tests/runtime/grammar.sh::a_schema_keyword_without_a_mask_is_refused`
- outcome `schema-malformed`: reading the JSON schema is refused, since <path> is <value>, and it must be <expected>; cause `schema-malformed`; test `tests/runtime/grammar.sh::a_malformed_schema_is_refused`
- outcome `grammar-too-large`: compiling the grammar <pattern> is refused, since its repeats unroll to more than <limit> states, more than a state index names; cause `grammar-too-large`; test `tests/runtime/grammar.sh::a_pattern_past_the_state_limit_is_refused`

### runtime.steer

From `asked` to `done` when a command reaches the step `ster.runtime.steer` declares, to check that each steering artifact was trained for this model at its width and layers, scale every vector by its strength (per layer when asked), write ablated directions out, keep to the passes asked for, and read a condition that gates steering; or to `refused`, naming its declared cause, when it cannot.

- outcome `runtime.steer-done`: done as `ster.runtime.steer` declares: check that each steering artifact was trained for this model at its width and layers, scale every vector by its strength (per layer when asked), write ablated directions out, keep to the passes asked for, and read a condition that gates steering; cause `success`; test `tests/runtime/device.sh`
- outcome `strength-unreadable`: reading the steering strength <given> is refused, since <given> is neither a number nor a list of layer:strength pairs; cause `strength-unreadable`; test `tests/runtime/steer.sh::a_strength_that_is_no_number_is_refused`
- outcome `strength-layer-absent`: scaling the <trait name> artifact layer by layer is refused, since --strength names layer <layer>, which the <trait name> artifact carries no vector at; cause `strength-layer-absent`; test `tests/runtime/steer.sh::a_strength_for_a_layer_the_artifact_lacks_is_refused`
- outcome `ablate-layers-many`: writing the <trait name> direction out of every layer is refused, since --ablate-everywhere takes an artifact of one layer, and the <trait name> artifact carries <count>; cause `ablate-layers-many`; test `tests/runtime/steer.sh::ablating_everywhere_with_several_layers_is_refused`
- outcome `condition-layer-absent`: reading the condition <trait name> at layer <layer> is refused, since the <trait name> artifact carries no vector at layer <layer>; cause `condition-layer-absent`; test `tests/runtime/steer.sh::a_condition_at_a_layer_the_artifact_lacks_is_refused`
- outcome `condition-threshold`: reading the condition <trait name> at layer <layer> is refused, since the condition threshold <threshold> is not a cosine similarity from -1 to 1; cause `condition-threshold`; test `tests/runtime/steer.sh::a_condition_threshold_past_one_is_refused`
- outcome `scope-unknown`: reading which passes steering applies to is refused, since <given> is not a set of positions steering applies to; cause `scope-unknown`; test `tests/runtime/steer.sh::an_unknown_steering_scope_is_refused`

### decisions.import

From `asked` to `done` when `ster decisions import` runs to read a JSONL export of context/options/label rows into one labelled choice question per row, reporting each refused row under its cause; or to `refused`, naming its declared cause, when it cannot.

- outcome `decisions.import-done`: done as `ster.decisions.import` declares: read a JSONL export of context/options/label rows into one labelled choice question per row, reporting each refused row under its cause; cause `success`; test `tests/serve/adapters.sh`
- outcome `rows-none`: declaring the generation engine is refused, since the engine samples at least one continuation per forward pass; cause `rows-none`; test `tests/serve/serve.sh::no_batch_row_is_refused_before_the_model_loads`

### runtime.engine

From `asked` to `done` when a command reaches the step `ster.runtime.engine` declares, to sample many continuations through one engine: rows admitted as rows finish, their keys and values in a declared pool of blocks shared by rows of one prompt; or to `refused`, naming its declared cause, when it cannot.

- outcome `runtime.engine-done`: done as `ster.runtime.engine` declares: sample many continuations through one engine: rows admitted as rows finish, their keys and values in a declared pool of blocks shared by rows of one prompt; cause `success`; test `tests/serve/adapters.sh`
- outcome `pool-empty`: declaring the generation engine's key-value pool is refused, since the key-value pool holds blocks of tokens, so it needs at least one block of at least one token; cause `pool-empty`; test `tests/serve/serve.sh::an_empty_pool_is_refused_before_the_model_loads`
- outcome `request-unfit`: admitting a continuation of <prompt> prompt tokens to the generation engine is refused, since its prompt and its longest continuation span <need> blocks of <block tokens> tokens, and the whole pool holds <blocks>, so it could never be admitted; cause `request-unfit`; test `tests/serve/serve.sh::a_request_no_pool_could_hold_is_refused`

### runtime.generate-serve

From `asked` to `done` when a command reaches the step `ster.runtime.generate` declares, to sample a continuation of an encoded prompt within the model's context, with steering artifacts added when given, the logits shaped by top-k, min-p, penalties and biases when asked, and spell the sampled tokens; or to `refused`, naming its declared cause, when it cannot.

- outcome `runtime.generate-serve-done`: done as `ster.runtime.generate` declares: sample a continuation of an encoded prompt within the model's context, with steering artifacts added when given, the logits shaped by top-k, min-p, penalties and biases when asked, and spell the sampled tokens; cause `success`; test `tests/serve/adapters.sh`
- outcome `bias-token-past`: biasing the logits of the tokens a request names is refused, since logit_bias names token <token>, and this model's tokens are 0 to <last>; cause `bias-token-past`; test `tests/serve/sampling.sh::a_bias_on_a_token_past_the_vocabulary_is_refused`

### grammar-serve

From `asked` to `done` when a command reaches the step `ster.grammar` declares, to compile a JSON schema or a pattern to an automaton over characters, and at every draw leave only the tokens whose text keeps the answer inside it, an end of sequence only once the answer is whole; or to `refused`, naming its declared cause, when it cannot.

- outcome `grammar-serve-done`: done as `ster.grammar` declares: compile a JSON schema or a pattern to an automaton over characters, and at every draw leave only the tokens whose text keeps the answer inside it, an end of sequence only once the answer is whole; cause `success`; test `tests/serve/adapters.sh`
- outcome `tool-undeclared`: forcing the tool call <name> is refused, since tool_choice names the function <name>, and the request's tools declare <declared>; cause `tool-undeclared`; test `tests/serve/structured.sh::a_forced_tool_the_request_lacks_is_refused`

### serve

From `asked` to `done` when `ster serve` runs to load one model, with its adapter when one is named and the adapters requests choose by name beside it, and answer OpenAI-style chat and text completion requests over HTTP through the generation engine, and the token-level sample, score and weights requests of distributed RL; or to `refused`, naming its declared cause, when it cannot.

- outcome `serve-done`: done as `ster.serve` declares: load one model, with its adapter when one is named and the adapters requests choose by name beside it, and answer OpenAI-style chat and text completion requests over HTTP through the generation engine, and the token-level sample, score and weights requests of distributed RL; cause `success`; test `tests/serve/adapters.sh`
- outcome `listen-unbound`: listening for generation requests at <address> is refused, since this machine would not bind the address: it is not one of this machine's, or another program holds its port; cause `listen-unbound`; test `tests/serve/serve.sh::an_address_this_machine_lacks_is_refused`
- outcome `request-unreadable`: reading a generation request to <route> is refused, since the request is not the HTTP request with a JSON object body <route> takes: <error>; cause `request-unreadable`; test `tests/serve/serve.sh::a_body_that_is_not_json_is_refused`
- outcome `route-unknown`: answering <method> <path> is refused, since the server answers POST /v1/chat/completions, POST /v1/completions, POST /v1/embeddings, GET /v1/models, POST /v1/ster/sample, POST /v1/ster/score and POST /v1/ster/weights, and nothing else; cause `route-unknown`; test `tests/serve/serve.sh::an_unknown_route_is_refused`
- outcome `field-unsupported`: reading a generation request to <route> is refused, since <field> asks for <what>, which this server does not do, and answering without it would not be the answer asked for; cause `field-unsupported`; test `tests/serve/serve.sh::a_request_for_echo_is_refused`
- outcome `body-too-large`: reading a generation request to <path> is refused, since its body is <bytes> bytes, more than the <limit> bytes this server reads; cause `body-too-large`; test `tests/serve/serve.sh::a_body_past_the_limit_is_refused`
- outcome `tokens-unfit`: reading the token ids of a request to <route> is refused, since <place> <found>, and this model reads ids 0 to <last> in sequences of at most <context> positions; cause `tokens-unfit`; test `tests/serve/serve.sh::a_token_past_the_vocabulary_is_refused`
- outcome `weights-token-unset`: guarding the weights route with the bearer in <variable> is refused, since --weights-token-env names <variable>, and the environment holds no bearer under it, so no request could prove it may replace the served weights; cause `weights-token-unset`; test `tests/serve/serve.sh::a_weights_bearer_variable_left_unset_is_refused`
- outcome `weights-unguarded`: replacing the served weights is refused, since this server was started without --weights-token-env, so no bearer can prove a request may replace its weights, and it refuses every one; cause `weights-unguarded`; test `debt`
- outcome `weights-unauthorized`: replacing the served weights is refused, since the request's Authorization <state>, and only the bearer in <variable> may replace the served weights; cause `weights-unauthorized`; test `tests/serve/serve.sh::a_weights_request_without_the_bearer_is_refused`
- outcome `weights-version-stale`: replacing the served weights with policy version <version> is refused, since the served weights are already policy version <current>, and a replacement must carry a later one, so that every answer's version names one set of weights; cause `weights-version-stale`; test `tests/serve/serve.sh::a_weights_version_not_above_the_served_one_is_refused`
- outcome `lora-unreadable`: reading the served adapter <given> is refused, since a served adapter is the name requests choose it by and its path, name=path, and <given> <why>; cause `lora-unreadable`; test `tests/serve/adapters.sh::a_served_adapter_without_its_name_is_refused`
- outcome `lora-name-taken`: serving the adapter <path> as <name> is refused, since <name> already names <taken>, and a request's model must choose one set of weights; cause `lora-name-taken`; test `tests/serve/adapters.sh::a_served_adapter_name_given_twice_is_refused`
- outcome `lora-vision`: serving the adapter <path> is refused, since it adapts the vision module <module>, and a request chooses an adapter set for the decoder's passes only; the image path keeps the adapters the model was loaded with; cause `lora-vision`; test `tests/serve/adapters.sh::a_served_adapter_on_the_vision_tower_is_refused`

### tune.strength

From `asked` to `done` when `ster vector evaluate --strengths`, `ster request vector/evaluate` run to measure how far each named strength moves the model's log-probability of every pair's positive side over its negative side, and choose the one that orders the most pairs; with neutral prompts, measure each strength's divergence from the unsteered model on their unsteered continuations; or to `refused`, naming its declared cause, when it cannot.

- outcome `tune.strength-done`: done as `ster.tune.strength` declares: measure how far each named strength moves the model's log-probability of every pair's positive side over its negative side, and choose the one that orders the most pairs; with neutral prompts, measure each strength's divergence from the unsteered model on their unsteered continuations; cause `success`; test `tests/steering/combine.sh`
- outcome `neutral-unpaired`: measuring what each strength does to neutral text is refused, since --neutral and --neutral-tokens go together: the prompts continued and how many tokens each continuation holds; Ster assumes neither; cause `neutral-unpaired`; test `tests/steering/side-effects.sh::neutral_prompts_without_a_length_are_refused`
- outcome `neutral-nothing`: measuring what each strength does to neutral text is refused, since the model ended every neutral prompt's continuation before its first token, so there is no continuation to measure a strength on; cause `neutral-nothing`; test `tests/steering/side-effects.sh::neutral_prompts_the_model_does_not_continue_are_refused`

### vector.combine

From `asked` to `done` when `ster vector combine` runs to write one steering artifact as the weighted sum of others' directions at every layer any of them carries, with named directions projected out, made unit-length, the length each layer's sum had kept; or to `refused`, naming its declared cause, when it cannot.

- outcome `vector.combine-done`: done as `ster.vector.combine` declares: write one steering artifact as the weighted sum of others' directions at every layer any of them carries, with named directions projected out, made unit-length, the length each layer's sum had kept; cause `success`; test `tests/steering/combine.sh`
- outcome `term-unreadable`: reading the term <given> is refused, since a term is an artifact's path and the weight it is added at, path:weight, and <given> <why>; cause `term-unreadable`; test `tests/steering/combine.sh::a_term_without_its_weight_is_refused`
- outcome `terms-none`: combining steering artifacts is refused, since a combination is the weighted sum of its terms, and it was given none; cause `terms-none`; test `tests/steering/combine.sh::a_combination_of_no_term_is_refused`
- outcome `models-differ`: combining steering artifacts is refused, since <path> is a direction of <model> (<hidden> wide), and <first> one of <first model> (<first hidden> wide), so their sum is a direction of neither; cause `models-differ`; test `tests/steering/combine.sh::artifacts_of_two_models_are_refused`
- outcome `combined-lengthless`: combining steering artifacts at layer <layer> is refused, since the weighted sum at layer <layer>, with the directions it is made orthogonal to written out, has no length, so it points nowhere; cause `combined-lengthless`; test `tests/steering/combine.sh::a_sum_that_cancels_is_refused`
- outcome `vector-combine-models-differ`: <action> <role> <path> is refused, since vector compare compares directions of one model: <first> is <first_model> at width <first_width>, <other> is <other_model> at width <other_width>, and two models' residual streams share no basis; cause `models-differ`; test `tests/steering/workflow.sh::artifacts_of_two_models_are_refused`

### vector.compare

From `asked` to `done` when `ster vector compare`, `ster request vector/compare` run to read two or more steering artifacts of one model, compare their unit directions at every shared layer, and cut them into the groups named; or to `refused`, naming its declared cause, when it cannot.

- outcome `vector.compare-done`: done as `ster.vector.compare` declares: read two or more steering artifacts of one model, compare their unit directions at every shared layer, and cut them into the groups named; cause `success`; test `tests/steering/combine.sh`
- outcome `artifacts-few`: <action> <role> <path> is refused, since vector compare needs at least two artifacts and got <count>: a comparison is between directions; cause `artifacts-few`; test `tests/steering/workflow.sh::one_artifact_to_compare_is_refused`
- outcome `clusters-past`: <action> <role> <path> is refused, since --clusters <clusters> cannot group <count> artifacts: at most one group per artifact; cause `clusters-past`; test `tests/steering/workflow.sh::more_groups_than_artifacts_are_refused`
- outcome `layer-uncarried`: scoring a text along the <trait> direction at layer <layer> is refused, since the artifact carries no vector at layer <layer>; it carries layers <carried>, and a text is scored along the direction at the layer it is read at; cause `layer-uncarried`; test `tests/steering/workflow.sh::a_layer_an_artifact_lacks_is_refused`
- outcome `layers-unshared`: <action> <role> <path> is refused, since the artifacts share no layer to compare at: no layer carries a direction in every one of them; cause `layers-unshared`; test `tests/steering/workflow.sh::artifacts_sharing_no_layer_are_refused`
- outcome `direction-lengthless`: scoring a text along the <trait> direction at layer <layer> is refused, since the artifact's direction at layer <layer> has no usable length (<length>): every value is zero, or too small to measure, so no token has a length along it; cause `direction-lengthless`; test `tests/steering/workflow.sh::a_direction_without_length_is_refused`
- outcome `vector-compare-layer-uncarried`: scoring a text along the <trait> direction at layer <layer> of a compared artifact is refused, since the artifact carries no vector at layer <layer>; it carries layers <carried>, and a text is scored along the direction at the layer it is read at; cause `layer-uncarried`; test `tests/steering/score.sh::a_layer_the_artifact_lacks_is_refused`
- outcome `vector-compare-direction-lengthless`: scoring a text along the <trait> direction at layer <layer> is refused, since the artifact's direction at layer <layer> has no usable length (<length>): every value is zero, or too small to measure, so no token has a length along it; cause `direction-lengthless`; test `tests/steering/score.sh::a_direction_without_length_is_refused`

### vector.interop

From `asked` to `done` when `ster vector export`, `ster vector import` run to write a steering artifact as a llama.cpp control vector (direction.N tensors in a GGUF file, N counted from 1) and read one back as a steering artifact of the model it is imported for; or to `refused`, naming its declared cause, when it cannot.

- outcome `vector.interop-done`: done as `ster.vector.interop` declares: write a steering artifact as a llama.cpp control vector (direction.N tensors in a GGUF file, N counted from 1) and read one back as a steering artifact of the model it is imported for; cause `success`; test `tests/steering/combine.sh`
- outcome `control-unreadable`: reading the control vector <path> is refused, since <path> is not a llama.cpp control vector: <error>; cause `control-unreadable`; test `tests/steering/interop.sh::a_file_that_is_no_control_vector_is_refused`
- outcome `control-width`: reading the control vector <path> for <model> is refused, since its <tensor> holds <found> values, and <model>'s residual stream is <hidden> wide; cause `control-width`; test `tests/steering/interop.sh::a_control_vector_of_another_width_is_refused`
- outcome `control-layer`: reading the control vector <path> for <model> is refused, since its <tensor> is added after layer <index> as llama.cpp counts them from 1, and <model>'s layers are 1 to <count> that way; cause `control-layer`; test `tests/steering/interop.sh::a_control_vector_past_the_model_is_refused`

### vector.project

From `asked` to `done` when `ster vector project`, `ster request vector/project` run to read every side of every pair at one layer unsteered and steered, and project both onto the principal components of the unsteered reads; or to `refused`, naming its declared cause, when it cannot.

- outcome `vector.project-done`: done as `ster.vector.project` declares: read every side of every pair at one layer unsteered and steered, and project both onto the principal components of the unsteered reads; cause `success`; test `tests/steering/combine.sh`
- outcome `reads-invariant`: projecting the <pairs> pairs of the "<trait>" pair set at layer <layer> is refused, since the unsteered reads at layer <layer> do not vary, so they have no component to project onto: every side reads the same state there; cause `reads-invariant`; test `tests/steering/workflow.sh::reads_that_do_not_vary_are_refused`

### vector.score

From `asked` to `done` when `ster vector score`, `ster request vector/score` run to read a text once at one layer and project each token's state onto the artifact's unit direction there; or to `refused`, naming its declared cause, when it cannot.

- outcome `vector.score-done`: done as `ster.vector.score` declares: read a text once at one layer and project each token's state onto the artifact's unit direction there; cause `success`; test `tests/steering/combine.sh`
- outcome `input-absent`: reading the text to score is refused, since give the text to score with --input or --input-file: the command scores one text and none was named; cause `input-absent`; test `tests/steering/score.sh::no_text_is_refused`
- outcome `input-twice`: reading the text to score is refused, since --input cannot be used with --input-file: give the text once, so it is clear which one is scored; cause `input-twice`; test `tests/steering/score.sh::a_text_and_a_text_file_are_refused`
- outcome `input-file-missing`: reading the text to score from <path> is refused, since no file is there: nothing at <path> is the text file --input-file names; cause `input-file-missing`; test `tests/steering/score.sh::a_missing_text_file_is_refused`
- outcome `text-blank`: reading the text to score from <source> is refused, since the text is empty; give the text to score: it holds no character but whitespace, so there is no token to read; cause `text-blank`; test `tests/steering/score.sh::an_empty_text_is_refused`

### vector.iti

From `asked` to `done` when `ster vector iti`, `ster request vector/iti` run to read every attention head's output on both sides of every pair, rank the heads by a logistic probe's accuracy on held-out pairs, and write the chosen heads' mass-mean shifts, mapped into the residual stream through each layer's output projection, as a steering artifact; or to `refused`, naming its declared cause, when it cannot.

- outcome `vector.iti-done`: done as `ster.vector.iti` declares: read every attention head's output on both sides of every pair, rank the heads by a logistic probe's accuracy on held-out pairs, and write the chosen heads' mass-mean shifts, mapped into the residual stream through each layer's output projection, as a steering artifact; cause `success`; test `tests/steering/combine.sh`
- outcome `heads-none`: choosing the attention heads an intervention moves is refused, since --heads 0 keeps no head, so the intervention would move nothing; cause `heads-none`; test `tests/steering/iti.sh::no_head_is_refused`
- outcome `heads-too-many`: choosing the attention heads an intervention moves is refused, since --heads <heads> asks for more heads than the <available> the selected layers hold; cause `heads-too-many`; test `tests/steering/iti.sh::more_heads_than_the_layers_hold_are_refused`
- outcome `heads-absent`: reading the attention heads of layer <layer> of <model> is refused, since layer <layer> mixes its positions without attention heads (a state-space, convolution or recurrent mixer), so it has no head output to probe; cause `heads-absent`; test `tests/steering/iti.sh::a_layer_without_attention_heads_is_refused`

### vector.sae

From `asked` to `done` when `ster vector sae feature`, `ster vector sae rank`, `ster request vector/sae-feature`, `ster request vector/sae-rank` run to read a sparse autoencoder in SAELens' or Gemma Scope's layout, write one feature's decoder direction as a steering artifact, and rank its features by how much more the pairs' positive sides activate them; or to `refused`, naming its declared cause, when it cannot.

- outcome `vector.sae-done`: done as `ster.vector.sae` declares: read a sparse autoencoder in SAELens' or Gemma Scope's layout, write one feature's decoder direction as a steering artifact, and rank its features by how much more the pairs' positive sides activate them; cause `success`; test `tests/steering/combine.sh`
- outcome `sae-unreadable`: reading the sparse autoencoder at <path> is refused, since <path> holds neither SAELens' cfg.json and sae_weights.safetensors nor Gemma Scope's params.npz: <error>; cause `sae-unreadable`; test `tests/steering/sae.sh::a_directory_without_an_autoencoder_is_refused`
- outcome `sae-shape`: reading the sparse autoencoder at <path> is refused, since its <tensor> is <found>, where an autoencoder of <features> features over a <width>-wide stream holds <expected>; cause `sae-shape`; test `tests/steering/sae.sh::weights_of_disagreeing_shapes_are_refused`
- outcome `sae-width`: reading <model>'s layer <layer> through the sparse autoencoder at <path> is refused, since the autoencoder reads a <width>-wide stream and the model's is <hidden> wide; cause `sae-width`; test `tests/steering/sae.sh::an_autoencoder_of_another_width_is_refused`
- outcome `feature-past`: taking feature <feature> of the sparse autoencoder at <path> is refused, since the autoencoder has features 0 to <last>, and <feature> is past them; cause `feature-past`; test `tests/steering/sae.sh::a_feature_past_the_autoencoder_is_refused`
- outcome `top-none`: ranking the sparse autoencoder's features is refused, since --top 0 ranks no feature; cause `top-none`; test `tests/steering/sae.sh::ranking_no_feature_is_refused`

### vector.direction

From `asked` to `done` when a command reaches the step `ster.vector.direction` declares, to fit a unit direction on one layer's reads of the pairs' positive and negative sides by caa, pca, logistic, median or lda with the settings stated, or draw a seeded random one at their width, keep the positions asked for, and score a direction by how it orders them; or to `refused`, naming its declared cause, when it cannot.

- outcome `vector.direction-done`: done as `ster.vector.direction` declares: fit a unit direction on one layer's reads of the pairs' positive and negative sides by caa, pca, logistic, median or lda with the settings stated, or draw a seeded random one at their width, keep the positions asked for, and score a direction by how it orders them; cause `success`; test `tests/steering/combine.sh`
- outcome `setting-invalid`: reading the estimator setting <setting> is refused, since <setting> must be <bound>, and no fit runs with <value>; cause `setting-invalid`; test `tests/steering/vectors/settings.sh::a_setting_no_fit_runs_with_is_refused`
- outcome `shrinkage-missing`: choosing the direction estimator --method lda is refused, since lda needs --lda-shrinkage, the weight of the identity added to the covariance it inverts, and Ster assumes none; cause `shrinkage-missing`; test `tests/steering/vectors/settings.sh::lda_without_a_shrinkage_is_refused`
- outcome `position-unknown`: choosing the positions a read keeps is refused, since <given> is not a position a read keeps; cause `position-unknown`; test `tests/steering/vectors/positions.sh::an_unknown_position_is_refused`
- outcome `position-promptless`: reading pair <index> at --position answer-mean is refused, since answer-mean averages the tokens of each side's answer after the pair's prompt, and pair <index> states no prompt; cause `position-promptless`; test `tests/steering/vectors/positions.sh::answer_mean_without_a_prompt_is_refused`
- outcome `position-pairless`: exporting a prompt set's states at --position answer-mean is refused, since answer-mean reads the answer after a pair's prompt, and a prompt set holds prompts, not pairs; cause `position-pairless`; test `tests/steering/vectors/positions.sh::answer_mean_on_a_prompt_set_is_refused`
- outcome `seed-missing`: drawing a random direction is refused, since --method random draws its direction from a seed, and none was given; Ster assumes no seed; cause `seed-missing`; test `tests/steering/vectors/layers.sh::a_random_method_without_a_seed_is_refused`
- outcome `seed-unused`: choosing the direction estimator --method <method> is refused, since --seed <seed> is read only by --method random, and <method> fits its direction from the pairs with no seed; cause `seed-unused`; test `tests/steering/vectors/layers.sh::a_seed_for_a_fitted_method_is_refused`

### vector.sweep

From `asked` to `done` when `ster vector sweep` runs to answer a prompt set with an artifact at every strength, at every layer it carries or at each named layer alone, and score every answer along a probe artifact as the steered model read it and by its likelihood under the unsteered model; or to `refused`, naming its declared cause, when it cannot.

- outcome `vector.sweep-done`: done as `ster.vector.sweep` declares: answer a prompt set with an artifact at every strength, at every layer it carries or at each named layer alone, and score every answer along a probe artifact as the steered model read it and by its likelihood under the unsteered model; cause `success`; test `tests/steering/combine.sh`
- outcome `strengths-none`: sweeping the strengths of <vector> is refused, since a sweep answers the prompts at each strength it is given, and it was given none; cause `strengths-none`; test `tests/steering/sweep.sh::a_sweep_of_no_strength_is_refused`
- outcome `layer-unswept`: sweeping the layers of <vector> is refused, since --layers names layer <layer>, and the artifact carries layers <carried>, so it steers nothing there; cause `layer-unswept`; test `tests/steering/sweep.sh::a_layer_the_artifact_lacks_is_refused`

### tuning-refusals
From `asked` to `done` when a command whose refusals `tuning` gathers runs, or to `refused` when it cannot do what it was asked.
- outcome `tuning-done`: the command does what it was asked and writes it to the product's state; cause `success`; test `tests/tuning/environment/protocol.sh`
- outcome `expert-decomposed`: reading the adapter spec is refused, since --dora decomposes each adapter against the weight it adapts, and <target> is one adapter shared by every routed expert of a layer, whose weights differ, so its magnitude has no one weight to be the norm of; cause `expert-decomposed`; test `tests/tuning/runs/adapters.sh::a_decomposed_expert_adapter_is_refused_before_the_model_loads`
- outcome `dora-quantized`: reading the adapter spec is refused, since --dora rescales each adapted row to a magnitude measured against the base weight, and --precision <precision> holds the base's projection weights quantized, so the magnitudes would be measured against weights the run does not compute with; cause `dora-quantized`; test `tests/tuning/runs/adapters.sh::a_decomposed_adapter_on_a_quantized_base_is_refused_before_the_model_loads`
- outcome `memory-causal-only`: setting <settings> on the T5 checkpoint is refused, since tiled attention and activation checkpointing are built into the causal decoder's attention and layer loop, and a T5 model runs its own encoder and decoder blocks; cause `memory-causal-only`; test `tests/tuning/memory/checkpointing.sh::a_t5_checkpoint_is_refused`
- outcome `checkpoint-unsupported`: checkpointing the activations of <model> is refused, since <model>'s layers carry <streams> beside the hidden state from one layer to the next, and a checkpointed layer keeps only its hidden state, so its rerun could not reach what those carry; cause `checkpoint-unsupported`; test `tests/tuning/memory/checkpointing.sh::a_model_with_streams_beside_the_hidden_state_is_refused`
- outcome `checkpoint-crossing`: checkpointing the activations of layer <layer> is refused, since layer <layer> leaves <left> in the forward pass for a later layer, which reads it past layer <layer>'s hidden state, so the gradient that later layer sends back through it would not reach the input a checkpointed layer keeps; cause `checkpoint-crossing`; test `tests/tuning/memory/checkpointing.sh::a_layer_sharing_its_keys_is_refused`
- outcome `tiles-unsupported`: attending in tiles (<flags>) through <model> is refused, since <model> runs <attention>, which takes each query's scores over every key as one matrix the tiles do not compute, so under these flags it would still form that matrix whole; cause `tiles-unsupported`; test `tests/tuning/memory/tiles.sh::an_attention_tiles_do_not_compute_is_refused`
- outcome `example-set-missing`: reading example set <path> is refused, since no file is there: nothing at <path> is the example set named; cause `example-set-missing`; test `tests/tuning/runs/examples.sh::a_missing_example_set_is_refused`
- outcome `example-set-empty`: reading example set <label> is refused, since example set <label> contains no examples; cause `example-set-empty`; test `tests/tuning/runs/examples.sh::an_example_set_without_examples_is_refused`
- outcome `example-blank`: reading example set <label> is refused, since example set <label> contains an empty prompt or completion; cause `example-blank`; test `tests/tuning/runs/examples.sh::an_example_with_an_empty_side_is_refused`
- outcome `system-blank`: reading example set <label> is refused, since example set <label> contains an empty system prompt; cause `system-blank`; test `tests/tuning/runs/examples.sh::an_empty_system_prompt_is_refused`
- outcome `example-conversation-unfit`: reading example set <label> is refused, since row <index> of example set <label> is no conversation an example trains on: <reason>; cause `example-conversation-unfit`; test `tests/tuning/runs/examples.sh::a_conversation_without_an_assistant_turn_is_refused`
- outcome `example-row-unknown`: reading example set <label> is refused, since row <index> of example set <label> is none of the forms an example row is read in: OpenAI's messages, ShareGPT's conversations, Alpaca's instruction and output, or prompt and completion; cause `example-row-unknown`; test `tests/tuning/runs/examples.sh::a_row_of_no_known_form_is_refused`
- outcome `gguf-unimportable`: importing the PEFT adapter at <path> is refused, since <model> is a GGUF checkpoint, and a PEFT adapter names the modules of the base model's safetensors release, which a GGUF file's tensor names are not; cause `gguf-unimportable`; test `tests/tuning/export/import.sh::a_gguf_base_is_refused`
- outcome `config-field`: importing the PEFT adapter at <path> is refused, since its adapter_config.json <state> <field>, which says <meaning>; cause `config-field`; test `tests/tuning/export/import.sh::a_config_without_its_rank_is_refused`
- outcome `peft-unsupported`: importing the PEFT adapter at <path> is refused, since its adapter_config.json states <field> <value>, and a Ster adapter <why>; cause `peft-unsupported`; test `tests/tuning/export/import.sh::a_setting_a_ster_adapter_cannot_carry_is_refused`
- outcome `weights-unplaced`: importing the PEFT adapter at <path> is refused, since its weights hold <name>, which adapts no projection of <model> a LoRA pair can sit on; cause `weights-unplaced`; test `tests/tuning/export/import.sh::a_tensor_of_another_model_is_refused`
- outcome `sites-uneven`: importing the PEFT adapter at <path> is refused, since it adapts <targets> at layers <layers>, but <target> of layer <layer> carries no pair, and a Ster adapter holds one on every target of every layer it names; cause `sites-uneven`; test `tests/tuning/export/import.sh::pairs_missing_from_a_layer_are_refused`
- outcome `teacher-unsteered`: importing the PEFT adapter at <path> is refused, since distillation needs a teacher that differs from the student, and without a --vector the teacher is the base model itself, whose answers the adapters would learn to give unchanged; cause `teacher-unsteered`; test `tests/tuning/verbs/distill.sh::distilling_without_a_vector_is_refused`
- outcome `distilled-over-source`: importing the PEFT adapter at <path> is refused, since the distilled examples would be written over the examples they are distilled from, which would lose the source's own completions; cause `distilled-over-source`; test `tests/tuning/verbs/distill.sh::writing_the_distilled_examples_over_their_source_is_refused`
- outcome `example-unsupported`: importing the PEFT adapter at <path> is refused, since the steered teacher answers each example's prompt, under its system turn when it has one, and example <index> is <form>, which the teacher cannot be asked; cause `example-unsupported`; test `tests/tuning/verbs/distill.sh::an_example_of_a_conversation_is_refused`
- outcome `answer-empty`: importing the PEFT adapter at <path> is refused, since the steered teacher ended its answer to example <index> before its first token, so there is no answer to train the adapters toward; cause `answer-empty`; test `tests/tuning/verbs/distill.sh::an_answer_the_teacher_never_gives_is_refused`
- outcome `reft-rank-none`: learning a representation edit is refused, since the edit is rank <rank>, and an edit of rank 0 moves no state; cause `reft-rank-none`; test `tests/tuning/verbs/reft.sh::an_edit_of_no_rank_is_refused`
- outcome `reft-images-unread`: learning a representation edit from <path> is refused, since example <index> shows <count> images, and a representation edit is learned on text examples alone; cause `reft-images-unread`; test `tests/tuning/verbs/reft.sh::an_example_with_images_is_refused`
- outcome `reft-nothing-fits`: learning a representation edit from <path> is refused, since every one of its <count> examples is longer than --max-sequence <max> tokens, so no step has an example to learn from; cause `reft-nothing-fits`; test `tests/tuning/verbs/reft.sh::examples_that_all_run_long_are_refused`
- outcome `intervention-malformed`: reading the intervention <path> is refused, since <what>; cause `intervention-malformed`; test `tests/tuning/verbs/reft.sh::an_intervention_that_is_not_one_is_refused`
- outcome `intervention-foreign`: applying the intervention <path> to <model> is refused, since it was learned on <trained> (<hidden> wide, layer <layer>), and <model> is <width> wide with <layers> layers, so it edits states it never read; cause `intervention-foreign`; test `tests/tuning/verbs/reft.sh::an_intervention_of_another_model_is_refused`
- outcome `rollout-batch-none`: starting group-relative policy optimization is refused, since group-relative policy optimization samples at least one completion per forward pass; cause `rollout-batch-none`; test `tests/tuning/runs/objectives.sh::no_rollout_row_is_refused_before_the_model_loads`
- outcome `nucleus-unscored`: starting group-relative policy optimization is refused, since group-relative policy optimization scores every sampled token under the whole temperature-scaled distribution it was drawn from; a nucleus below 1 draws from a truncated distribution those log-probabilities do not describe, so the update would not be the policy gradient and the KL estimate would be biased; cause `nucleus-unscored`; test `tests/tuning/runs/objectives.sh::a_nucleus_below_one_is_refused_before_the_model_loads`
- outcome `environment-with-user`: starting group-relative policy optimization is refused, since an environment writes the user's turns itself, so a simulated user beside it would write them a second time; cause `environment-with-user`; test `tests/tuning/runs/objectives.sh::an_environment_beside_a_simulated_user_is_refused`
- outcome `ipo-prompt-absent`: starting <subject> with the <loss> loss is refused, since <loss> divides each side's log-probability by the number of completion tokens, and pair <index> states no prompt, so which of its tokens are the completion is unknown: a question written into both sides would be counted as completion and shrink the margin by its length; cause `ipo-prompt-absent`; test `tests/tuning/runs/objectives.sh::ipo_on_pairs_without_a_prompt_is_refused`
- outcome `loss-setting-missing`: starting <subject> with the <loss> loss is refused, since the <loss> loss needs --<flag>, <meaning>, and Ster assumes none; cause `loss-setting-missing`; test `tests/tuning/verbs/preference.sh::a_loss_without_its_setting_is_refused`
- outcome `loss-setting-unusable`: starting <subject> with the <loss> loss is refused, since --<flag> <value> is not <bound>, and the <loss> loss takes no other; cause `loss-setting-unusable`; test `tests/tuning/verbs/preference.sh::a_loss_setting_out_of_range_is_refused`
- outcome `loss-setting-unused`: starting <subject> with the <loss> loss is refused, since --<flag> is read only by the <reader> loss, and the <loss> loss would ignore it; cause `loss-setting-unused`; test `tests/tuning/verbs/preference.sh::a_setting_another_loss_reads_is_refused`
- outcome `reward-prompts-mixed`: starting reward modeling is refused, since the reward model scores a completion inside policy optimization in exactly the rendering it was trained on, prompt and answer or answer alone, and this pair set mixes both, so no one rendering describes it; cause `reward-prompts-mixed`; test `tests/tuning/runs/objectives.sh::a_reward_set_mixing_prompted_and_bare_pairs_is_refused`
- outcome `rendering-unrecorded`: loading the reward artifact <path> as the judge is refused, since the artifact's training report does not record <field>, so how its pairs were rendered is unknown, and a judge scoring completions in another rendering than it was trained on reads a space it was not fitted in; cause `rendering-unrecorded`; test `tests/tuning/runs/reward.sh::a_reward_artifact_without_its_rendering_is_refused`
- outcome `rendering-lost`: loading the reward artifact <path> as the judge is refused, since the reward artifact was trained on pairs its model's chat template rendered, and the model now resolves no template, so its completions cannot be rendered the way the judge was trained on them; cause `rendering-lost`; test `tests/tuning/runs/reward.sh::a_reward_artifact_whose_template_is_gone_is_refused`
- outcome `images-unshown`: judging the completions of prompt <index> with the reward artifact <path> is refused, since prompt <index> shows <count> image(s), and the reward artifact was trained on pairs without images, so it would judge answers about images it has never been shown, and its scores would look ordinary; cause `images-unshown`; test `tests/tuning/runs/reward.sh::a_text_reward_artifact_is_refused_for_prompts_with_images`
- outcome `grad-norm-unusable`: starting <subject> is refused, since <subject> clips each step's whole gradient to --max-grad-norm, which must be a finite number above zero: at zero or below every step would be erased, and a norm that is not a number clips nothing; cause `grad-norm-unusable`; test `tests/tuning/scales/settings.sh::an_unusable_gradient_norm_is_refused_before_the_model_loads`
- outcome `optimizer-setting`: starting the optimizer of <subject> is refused, since --<flag> <value> is not <bound>, and AdamW takes no other; cause `optimizer-setting`; test `tests/tuning/scales/settings.sh::an_optimizer_setting_out_of_range_is_refused`
- outcome `validation-unpaired`: scoring a held-out set during the run is refused, since the held-out set <set> names is scored every --eval-every steps, so <given> needs <missing>; Ster assumes neither; cause `validation-unpaired`; test `tests/tuning/scales/settings.sh::validation_without_its_pair_is_refused`
- outcome `keep-unknown`: reading which weights the run writes is refused, since --keep <value> is neither last, the weights of the last step, nor best, those of the lowest held-out loss; cause `keep-unknown`; test `tests/tuning/scales/settings.sh::an_unknown_keep_is_refused`
- outcome `pack-narrow`: packing the examples into rows of <pack> tokens is refused, since an example may be as long as --max-sequence <max> tokens, and a row of <pack> could not hold it; cause `pack-narrow`; test `tests/tuning/scales/packing.sh::a_pack_narrower_than_an_example_is_refused`
- outcome `pack-unfit`: packing the examples of a run on <model> is refused, since <why>, so an example packed beside others would not read what it reads alone; cause `pack-unfit`; test `tests/tuning/scales/packing.sh::a_model_that_cannot_pack_is_refused`
- outcome `pack-images`: packing the examples of the set <set> is refused, since example <index> shows images, whose features fill the image tokens of a row of its own; cause `pack-images`; test `tests/tuning/scales/packing.sh::examples_with_images_are_not_packed`
- outcome `update-count-none`: starting group-relative policy optimization is refused, since group-relative policy optimization requires <flag> of at least one; cause `update-count-none`; test `tests/tuning/updates/refusals.sh::a_count_of_zero_is_refused_before_the_model_loads`
- outcome `updates-unclipped`: starting group-relative policy optimization is refused, since <steps> optimizer steps on one rollout batch move the policy away from the one that sampled it, and only a clipped ratio bounds how far a token's weight follows it; cause `updates-unclipped`; test `tests/tuning/updates/refusals.sh::several_updates_without_a_clip_are_refused`
- outcome `clip-unusable`: starting group-relative policy optimization is refused, since a clip bound is how far the ratio may move from one, so <flag> must be a finite number above zero, and a lower bound below one, because a ratio is never negative; cause `clip-unusable`; test `tests/tuning/updates/refusals.sh::an_unusable_clip_is_refused_before_the_model_loads`
- outcome `clip-unused`: starting group-relative policy optimization is refused, since <flag> clips the <kind> ratio, and --ratio <ratio> computes the other one, so the bound would clip nothing; cause `clip-unused`; test `tests/tuning/updates/refusals.sh::a_clip_of_the_other_ratio_is_refused`
- outcome `mini-batches-exceed-groups`: starting group-relative policy optimization is refused, since each mini-batch steps on at least one of the step's <groups> groups, so <mini> mini-batches would leave some with nothing to step on; cause `mini-batches-exceed-groups`; test `tests/tuning/updates/refusals.sh::more_mini_batches_than_groups_are_refused`
- outcome `tis-cap-unusable`: starting group-relative policy optimization is refused, since each token's importance weight between the trainer and the sampler is truncated at --tis-cap, which must be a finite number above zero; cause `tis-cap-unusable`; test `tests/tuning/updates/refusals.sh::an_unusable_tis_cap_is_refused_before_the_model_loads`
- outcome `overlong-buffer-unfit`: starting group-relative policy optimization is refused, since the overlong penalty grows over the last --overlong-buffer tokens before --max-new-tokens, so the buffer holds at least one token and no more than the budget; cause `overlong-buffer-unfit`; test `tests/tuning/updates/refusals.sh::an_overlong_buffer_past_the_budget_is_refused`
- outcome `checkpoint-mid-batch`: starting group-relative policy optimization is refused, since a checkpoint is written between rollout batches, and each batch takes <steps> optimizer steps, so --checkpoint-every must count whole batches; cause `checkpoint-mid-batch`; test `tests/tuning/updates/refusals.sh::a_checkpoint_inside_a_batch_is_refused`
- outcome `resample-cap-reached`: drawing the groups of optimizer step <step> is refused, since dynamic sampling drew the <cap> extra prompts --max-extra-draws allows and holds <kept> of the <wanted> groups whose rewards differ that --groups-per-step asks for; cause `resample-cap-reached`; test `tests/tuning/updates/resample.sh::a_spent_resampling_cap_is_refused`
- outcome `groups-uniform`: drawing the groups of iteration <iteration> is refused, since dynamic sampling drew every prompt of the iteration and every group's rewards were all equal, so the iteration has no group to step on; cause `groups-uniform`; test `tests/tuning/updates/resample.sh::an_iteration_of_uniform_groups_is_refused`
- outcome `truncated-all`: stepping on the groups of iteration <iteration> is refused, since every completion of the iteration ran to --max-new-tokens and --mask-truncated leaves every such completion out of the loss, so the iteration has no token to step on; cause `truncated-all`; test `tests/tuning/updates/runs.sh::an_iteration_of_truncated_completions_is_refused`
- outcome `rank-outside`: joining the run's <world> ranks is refused, since --world-rank <rank> names no rank of a world of <world>; ranks count from 0 to <last>; cause `rank-outside`; test `tests/tuning/ranks/distributed.sh::a_rank_outside_the_world_is_refused`
- outcome `rendezvous-unbound`: listening for the run's other ranks at <address> as rank 0 is refused, since rank 0 cannot listen at the --rendezvous address, so no other rank can join it; cause `rendezvous-unbound`; test `tests/tuning/ranks/distributed.sh::a_rendezvous_rank_zero_cannot_listen_at_is_refused`
- outcome `rendezvous-unreachable`: joining rank 0 at <address> as rank <rank> is refused, since rank 0 did not answer at the --rendezvous address within --rank-timeout <timeout> seconds; cause `rendezvous-unreachable`; test `tests/tuning/ranks/distributed.sh::a_rank_zero_that_never_starts_is_named`
- outcome `ranks-missing`: waiting at <address> for the run's <world> ranks is refused, since rank <missing> did not join within --rank-timeout <timeout> seconds; cause `ranks-missing`; test `tests/tuning/ranks/distributed.sh::a_rank_that_never_joins_is_named`
- outcome `world-disagrees`: admitting rank <rank> to the run at <address> is refused, since rank <rank> declares a world of <declared> ranks and rank 0 a world of <world>; cause `world-disagrees`; test `tests/tuning/ranks/distributed.sh::ranks_that_disagree_on_the_world_size_are_refused`
- outcome `rank-twice`: admitting rank <rank> to the run at <address> is refused, since two processes declare --world-rank <rank>, so one rank of the world has two processes and another none; cause `rank-twice`; test `tests/tuning/ranks/distributed.sh::two_processes_with_one_rank_are_refused`
- outcome `rank-failed`: <phase> as rank <rank> is refused, since rank <failed> stopped, so the run's ranks can no longer take a step together and every rank stops; cause `rank-failed`; test `tests/tuning/ranks/distributed.sh::a_rank_that_fails_is_named_by_the_others`
- outcome `rank-silent`: <phase> as rank <rank> is refused, since rank <failed> sent nothing for --rank-timeout <timeout> seconds: it, or a rank waiting on another before it in the ring, stopped answering; cause `rank-silent`; test `tests/tuning/ranks/distributed.sh::a_rank_that_stops_answering_is_named`
- outcome `ranks-diverge`: <phase> as rank <rank> is refused, since rank <failed> sent <sent> values where this rank holds <held>: the two ranks train different tensors; cause `ranks-diverge`; test `tests/tuning/ranks/distributed.sh::ranks_training_different_adapters_are_refused`
- outcome `full-precision`: starting a full-parameter run of <subject> is refused, since --full trains the base weights themselves, and a weight held at <precision> rounds away an update below its own ulp, so every base weight is held and stepped in f32; cause `full-precision`; test `tests/tuning/ranks/full.sh::a_full_run_in_half_precision_is_refused`
- outcome `full-reference`: starting a full-parameter run of group-relative policy optimization is refused, since the KL term is measured against a frozen reference, and --full trains the base weights the reference otherwise is, so without a reference of its own the reference would move with the policy and the term would be zero; cause `full-reference`; test `tests/tuning/ranks/full.sh::a_full_policy_run_with_a_kl_term_is_refused`
- outcome `full-stale`: opening every base weight of <model> to train is refused, since the decoder holds <count> tensors it computed from the stored weights when it was built, so a step would change the stored weights and leave these as they were; cause `full-stale`; test `tests/tuning/ranks/full.sh::a_decoder_that_copies_its_weights_is_refused`
- outcome `full-gguf`: starting a full-parameter run of <model> is refused, since <model> is one GGUF file of quantized tensors, and a full-parameter run writes every trained weight back in the layout and dtype its source stored it in; cause `full-gguf`; test `tests/tuning/ranks/full.sh::a_full_run_of_a_gguf_model_is_refused`
- outcome `full-unstored`: writing the trained weights of <model> to <output> is refused, since the decoder trained <name>, which <model>'s weight files store under no name of that form: its release names its tensors its own way; cause `full-unstored`; test `tests/tuning/ranks/full.sh::a_trained_weight_the_source_does_not_store_is_refused`
- outcome `mesh-indivisible`: laying out the run's <world> ranks is refused, since --world-size <world> is not a multiple of --tensor-parallel <tensor>, so the ranks cannot form whole tensor-parallel groups; cause `mesh-indivisible`; test `tests/tuning/ranks/parallel.sh::a_world_that_is_no_multiple_of_the_split_is_refused`
- outcome `split-disagrees`: admitting rank <rank> to the run at <address> is refused, since rank <rank> splits every projection across <declared> tensor-parallel ranks and rank 0 across <tensor>, so the ranks would hold slices of different widths; cause `split-disagrees`; test `tests/tuning/ranks/parallel.sh::ranks_that_disagree_on_the_split_are_refused`
- outcome `parallel-unfull`: starting <subject> with <flag> is refused, since <flag> splits or shards the base weights a full-parameter run trains, and this run trains adapters; cause `parallel-unfull`; test `tests/tuning/ranks/parallel.sh::a_split_without_full_is_refused`
- outcome `tp-unsplittable`: splitting <model> across <tensor> tensor-parallel ranks is refused, since <model> has <features>, which the column and row split of separate query, key, value, output, gate, up and down projections does not divide; cause `tp-unsplittable`; test `tests/tuning/ranks/parallel.sh::a_decoder_the_split_cannot_divide_is_refused`
- outcome `tp-indivisible`: splitting <model> across <tensor> tensor-parallel ranks is refused, since <what> is <count>, which <tensor> ranks cannot share in equal whole parts; cause `tp-indivisible`; test `tests/tuning/ranks/parallel.sh::a_split_that_does_not_divide_the_heads_is_refused`
- outcome `sharded-sampling`: starting group-relative policy optimization with --shard-parameters is refused, since a rank that samples its own rollouts with sharded weights would gather every projection's weight from the other ranks once per sampled token, and the ranks' rollouts end at different lengths; cause `sharded-sampling`; test `tests/tuning/ranks/parallel.sh::sharded_policy_optimization_without_a_rollout_server_is_refused`
- outcome `parallel-external`: starting group-relative policy optimization across <tensor> tensor-parallel ranks is refused, since the rewards come from <source>, which every tensor-parallel rank of a group would ask on its own, and ranks that read different rewards would step their slices of one model toward different policies; cause `parallel-external`; test `tests/tuning/ranks/parallel.sh::tensor_parallel_policy_optimization_against_an_outside_service_is_refused`
- outcome `weights-token-absent`: reading the token the rollout server takes weights with is refused, since the environment variable <name> that --weights-token-env names is <state>, and the rollout server takes a step's weights only with its token; cause `weights-token-absent`; test `tests/tuning/ranks/remote.sh::a_weights_token_that_is_not_set_is_refused`
- outcome `remote-unfull`: starting group-relative policy optimization with --rollout-server is refused, since the rollout server is pushed every step's weights as a checkpoint directory it loads, which a full-parameter run writes and an adapter run does not; cause `remote-unfull`; test `tests/tuning/ranks/remote.sh::a_rollout_server_for_an_adapter_run_is_refused`
- outcome `environment-not-http`: reading the environment --environment names is refused, since the environment <value> is not an http:// or https:// address, and an environment is asked over HTTP after every assistant turn; cause `environment-not-http`; test `tests/tuning/environment/protocol.sh::an_environment_that_is_no_address_is_refused`
- outcome `environment-unreachable`: asking the environment <url> for its answer to the conversation so far is refused, since no answer came from the environment <url>: nothing listens there, its name does not resolve, or the connection broke; cause `environment-unreachable`; test `tests/tuning/environment/protocol.sh::an_environment_nothing_listens_at_is_refused`
- outcome `environment-refused`: asking the environment <url> for its answer to the conversation so far is refused, since the environment <url> answered HTTP <status>, which says the request itself is wrong: it takes another body than an object of `messages` or another address; cause `environment-refused`; test `tests/tuning/environment/protocol.sh::an_environment_answering_an_error_status_is_refused`
- outcome `environment-unauthorized`: asking the environment <url> for its answer to the conversation so far is refused, since the environment <url> answered HTTP <status>: it does not accept the bearer token sent, or wants one and none was sent; cause `environment-unauthorized`; test `tests/tuning/environment/protocol.sh::an_environment_refusing_the_bearer_is_refused`
- outcome `environment-limited`: asking the environment <url> for its answer to the conversation so far is refused, since the environment <url> answered HTTP 429: it limits how often it is asked, and this run passed the limit; cause `environment-limited`; test `tests/tuning/environment/protocol.sh::an_environment_limiting_requests_is_refused`
- outcome `environment-failing`: asking the environment <url> for its answer to the conversation so far is refused, since the environment <url> answered HTTP <status>: it failed on its side, so the request was right and the environment could not answer it; cause `environment-failing`; test `tests/tuning/environment/protocol.sh::an_environment_failing_on_its_side_is_refused`
- outcome `environment-answer-unreadable`: reading the environment's answer from <url> is refused, since the answer could not be read whole: the connection broke off midway, or its body does not decode as the Content-Encoding the environment declared; cause `environment-answer-unreadable`; test `tests/tuning/environment/protocol.sh::an_environment_answer_that_does_not_decode_is_refused`
- outcome `environment-not-text`: reading the environment's answer from <url> is refused, since the environment <url> answered bytes that are not UTF-8 text, and its answer is read from a JSON document; cause `environment-not-text`; test `tests/tuning/environment/protocol.sh::an_environment_answer_that_is_not_text_is_refused`
- outcome `environment-not-json`: reading the environment's answer from <url> is refused, since the environment <url> answered text that is not JSON, and its answer is read from a JSON document; cause `environment-not-json`; test `tests/tuning/environment/protocol.sh::an_environment_answer_that_is_not_json_is_refused`
- outcome `environment-answer-malformed`: reading the environment's answer to assistant turn <turn> from <url> is refused, since the environment <url> answered without <field>; cause `environment-answer-malformed`; test `tests/tuning/environment/protocol.sh::an_environment_answer_of_another_shape_is_refused`
- outcome `environment-reward-absent`: reading the environment's answer to assistant turn <turn> from <url> is refused, since the environment <url> answered without a number at /reward, and a reward that is missing is not zero; cause `environment-reward-absent`; test `tests/tuning/environment/protocol.sh::an_environment_answer_without_a_reward_is_refused`
- outcome `environment-observation-absent`: reading the environment's answer to assistant turn <turn> from <url> is refused, since the environment <url> answered that the conversation goes on (done false) with no observation, so there is no user turn to continue it with; cause `environment-observation-absent`; test `tests/tuning/environment/protocol.sh::an_environment_going_on_without_an_observation_is_refused`
- outcome `gradient-not-finite`: clipping the gradient of optimizer step <step> is refused, since the whole gradient of the step's loss has a norm that is not a finite number, so scaling it to --max-grad-norm <max> would write not-a-number into every trained tensor; the step is refused before any tensor moves; cause `gradient-not-finite`; test `tests/tuning/scales/settings.sh::a_gradient_that_is_not_finite_is_refused`

### model.vision

From `asked` to `done` when a command reaches the step `ster.model.vision` declares, to read images into a Wisent vision-language checkpoint: its preprocessing file, the image files, and the image tokens their features replace; or to `refused`, naming its declared cause, when it cannot.

- outcome `model.vision-done`: done as `ster.model.vision` declares: read images into a Wisent vision-language checkpoint: its preprocessing file, the image files, and the image tokens their features replace; cause `success`; test `debt`
- outcome `absent`: reading <count> image(s) with <model> is refused, since <model>'s config states no vision_config, or it is not a Llama-layout decoder, so it has no vision tower to read an image with; cause `absent`; test `debt`
- outcome `preprocessor-absent`: reading <role> <path> is refused, since the model's config states vision_config, and <path> does not exist: a vision-language checkpoint states its image preprocessing beside config.json; cause `preprocessor-absent`; test `debt`
- outcome `image-undecodable`: decoding the image <path> is refused, since <path> is not a PNG or JPEG image of 8-bit samples: <error>; cause `image-undecodable`; test `debt`
- outcome `token-in-text`: placing <placed> image token(s) before the prompt is refused, since the prompt's text encodes to the image token <token> <found> time(s), at position(s) <positions>, and Ster places every image token itself; a token the text spells would take an image's features without an image; cause `token-in-text`; test `debt`
- outcome `tokens-unmatched`: splicing image features into the token embeddings is refused, since the pass holds <positions> position(s) of image token <token>, and the images given with it have <rows> feature rows: every image token takes exactly one row; cause `tokens-unmatched`; test `debt`
- outcome `images-unread`: reading example <index> of <label> to <purpose> is refused, since example <index> names <count> image(s), and <purpose> scores text only: its passes hand the model no image features, so the image tokens would be read as text; cause `images-unread`; test `debt`
- outcome `untrainable`: <step> vision adapters on the <part> of <model> is refused, since <model>'s config states no vision_config, so it has no <part> for an adapter to sit beside; cause `untrainable`; test `debt`
- outcome `full-unadapted`: placing <part> adapters for <subject> is refused, since a full-parameter run trains the decoder's own weights and places no adapter, so --train-vision <part> would train nothing; cause `full-unadapted`; test `debt`
- outcome `module-unknown`: placing the vision adapter on <module> is refused, since the adapter adapts <module>, and <place> has no such projection: the adapter was trained on a tower of another depth or layout; cause `module-unknown`; test `debt`
- outcome `unexportable`: <step> an adapter with <count> vision module(s), the first <module> is refused, since the format has a place for the decoder's adapters and none for the image path's, so writing it would drop <count> trained pair(s) without a word; cause `unexportable`; test `debt`
- outcome `pair-images-unread`: reading pair <index> of <label> to <purpose> is refused, since pair <index> names <count> image(s), and <purpose> reads text only: its passes hand the model no image features, so the image tokens would be read as text; cause `pair-images-unread`; test `debt`
- outcome `prompt-images-unread`: reading prompt <index> of the prompt set to <purpose> is refused, since prompt <index> names <count> image(s), and <purpose> reads its prompts as text only: no image features reach the model, so the image tokens would be read as text; cause `prompt-images-unread`; test `debt`

## Class questions
### outcome-completeness
Every step ends with no checkpoint due, a checkpoint written and sent, or written and said unsent.

### human-in-flow
None: the cadence, the send and the fetch run without the researcher.

### every-variant
Every objective (sft, distill, dpo, bipo, reward, grpo, decide) checkpoints through the same keep; GRPO checkpoints only between rollout batches.

### identity-model
A run is its checkpoint directory's name, locally and in the object store.

### impossibility-after-attempt
A checkpoint not sent stays on the host; the next one is sent whole.

### user-alternative-path
`--checkpoint DIR --checkpoint-every N` for a cadence by steps; copying DIR by hand to the host that resumes.

### observability
Each checkpoint written, sent, unsent and fetched is said as progress; the report lists the steps checkpointed.

## Decisions
- `default-checkpoint` [taken-by-session 2026-11-29] `ster tune` without `--checkpoint` writes to `~/.ster/runs/<id>/` (or the `--resume` directory) after 30 minutes of work, rounded to steps; `--no-checkpoint` turns it off. Why: decision D1 of plany-v2/ster/steering, made up by an agent, not the operator. Rank 0's clock decides across ranks so every rank takes part in the same checkpoints.
- `any-mesh-resume` [taken-by-session 2026-11-29] A whole checkpoint resumes on any mesh: model, data and objective bind, the world size and split are recorded only. Why: decision D2 of plany-v2/ster/steering, made up by an agent, not the operator.
- `off-host` [taken-by-session 2026-11-29] After every `latest`, rank 0 sends the directory to `stado://ster/runs/<id>/`; `--resume` without the local directory fetches it. Why: decision D3 of plany-v2/ster/steering, made up by an agent, not the operator. The send runs in the step that wrote the checkpoint, so `--rank-timeout` must cover it on a shared run.
