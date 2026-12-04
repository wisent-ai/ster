# How a loaded model's runtime fails

Every declared way a model fails once its weights are mapped: turning a
prompt, a training example, a preference side, a conversation or an answer
label into the token ids the checkpoint expects, through its tokenizer and,
when the run applies it, its chat template. Loading the model is on
[model.md](model.md). How a refusal reads and which status it exits with is
on [How Ster fails](../errors.md).

Everything below the marker is
`ster errors list --markdown --page docs/guide/errors/runtime.md`;
`tests/errors/catalogue.sh` refuses a page that
differs from it.

<!-- generated: ster errors list --markdown -->
## `ster.runtime.device`

read --device and --precision and open the device the weights are mapped on, at the dtype it can multiply in

Started through: run only by the functionalities that use it. Uses: none. Failure catalogue `ster.runtime.device`: 6 declared cause(s) of its own.

<a id="ster-runtime-device-device-unknown"></a>

### `ster.runtime.device.device-unknown`

- **What failed:** reading the device
- **Cause:** unknown device {value}; expected cpu, metal, cuda, or cuda:N
- **Observed state shown:** --device {value}
- **Fix:** give --device cpu, metal, cuda (the first GPU) or cuda:N (the GPU at N, counted from 0)
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/runtime/device.sh::an_unknown_device_is_refused`

<a id="ster-runtime-device-ordinal-invalid"></a>

### `ster.runtime.device.ordinal-invalid`

- **What failed:** reading the device
- **Cause:** --device {value} names no CUDA device: the ordinal after cuda: is {ordinal}, which is no whole number counted from 0
- **Observed state shown:** --device {value}; reading {ordinal} as a number: {error}
- **Fix:** give --device cuda:N with N the GPU's index as the driver counts them (nvidia-smi lists them), such as cuda:1, or cuda for the first
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/runtime/device.sh::a_cuda_ordinal_that_is_no_number_is_refused`

<a id="ster-runtime-device-device-unbuilt"></a>

### `ster.runtime.device.device-unbuilt`

- **What failed:** opening the {device} device
- **Cause:** this Ster binary was built without the {device} feature
- **Observed state shown:** --device {device}
- **Fix:** run with --device cpu, or install the Ster build for this machine that carries {device}
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/runtime/device.sh::a_device_this_build_lacks_is_refused`

<a id="ster-runtime-device-device-unopened"></a>

### `ster.runtime.device.device-unopened`

- **What failed:** opening the {device} device
- **Cause:** this build carries the {backend} backend, and the machine's {backend} driver opened no device: no such GPU is present, or its driver refused (too old, or held by another process)
- **Observed state shown:** --device {device}; the driver answered: {error}
- **Fix:** run with --device cpu, or check that this machine's {backend} driver answers
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/runtime/device.sh::a_device_that_does_not_open_is_refused`

<a id="ster-runtime-device-precision-unknown"></a>

### `ster.runtime.device.precision-unknown`

- **What failed:** reading the precision
- **Cause:** unknown precision {value}; expected f32, f16, bf16, q8, or q4
- **Observed state shown:** --precision {value}
- **Fix:** give --precision f32, f16, bf16, q8 or q4
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/runtime/device.sh::an_unknown_precision_is_refused`

<a id="ster-runtime-device-bf16-on-cpu"></a>

### `ster.runtime.device.bf16-on-cpu`

- **What failed:** mapping the weights of {model} at bf16 on the cpu
- **Cause:** bf16 has no CPU matmul kernel in this Candle build, so the run would load the whole checkpoint and then fail at its first projection
- **Observed state shown:** --precision bf16 --device cpu (cpu is the device when --device is left out); nothing of {model} was read
- **Fix:** use --precision f16 for half precision on cpu, or --device metal or --device cuda for bf16
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/runtime/device.sh::bf16_on_the_cpu_is_refused`

## `ster.runtime.encode`

tokenize a prompt, a training example, a preference side, a conversation or an answer label the way this checkpoint expects, through its chat template when the run applies one

Started through: run only by the functionalities that use it. Uses: `ster.chat.template`. Failure catalogue `ster.runtime.encode`: 8 declared cause(s) of its own.

<a id="ster-runtime-encode-text-blank"></a>

### `ster.runtime.encode.text-blank`

- **What failed:** encoding the {what}
- **Cause:** the {what} is empty or only whitespace, so there is nothing to encode
- **Observed state shown:** {what}: {text}
- **Fix:** give the {what} at least one word
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/runtime/encode.sh::a_blank_prompt_is_refused`

<a id="ster-runtime-encode-tokens-none"></a>

### `ster.runtime.encode.tokens-none`

- **What failed:** encoding the {what}
- **Cause:** this model's tokenizer turns {text} into no tokens, so the model has nothing to read
- **Observed state shown:** {what}: {text}; token ids: []
- **Fix:** give the {what} text this model's tokenizer keeps, or use the checkpoint's own tokenizer.json if a normalizer added to it removes this text
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/runtime/encode.sh::text_the_tokenizer_drops_is_refused`

<a id="ster-runtime-encode-tokenizer-failed"></a>

### `ster.runtime.encode.tokenizer-failed`

- **What failed:** encoding the {what}
- **Cause:** the tokenizers library refused to encode the text: the tokenizer.json's normalizer, pre-tokenizer or model raised on it (a byte its vocabulary cannot represent, a pattern that fails on the text)
- **Observed state shown:** {what}: {text}; the library answered: {error}
- **Fix:** use the tokenizer.json the checkpoint was published with, unedited
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/runtime/encode.sh::a_text_the_tokenizer_raises_on_is_refused`

<a id="ster-runtime-encode-piece-unknown"></a>

### `ster.runtime.encode.piece-unknown`

- **What failed:** encoding the {what}
- **Cause:** the text holds a piece the tokenizer's vocabulary lacks, and its tokenizer.json names no unknown token (unk_id) to stand in for it
- **Observed state shown:** {what}: {text}; the tokenizer holds {vocabulary} tokens; the library answered: {error}
- **Fix:** write the {what} with words the vocabulary holds, or use a tokenizer.json whose model names an unk_token
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/runtime/encode.sh::a_text_the_tokenizer_refuses_is_refused`

<a id="ster-runtime-encode-token-past-embeddings"></a>

### `ster.runtime.encode.token-past-embeddings`

- **What failed:** encoding the {what}
- **Cause:** the tokenizer gives {token} the id {id}, past the model's embedding table of {rows} rows: the tokenizer.json is not the one this checkpoint was trained with
- **Observed state shown:** {what}: {text}; {token} at position {position} is id {id}; the embedding table holds ids 0 to {last}
- **Fix:** load the checkpoint with the tokenizer.json it was published with, or one whose ids stay below config.json's vocab_size of {rows}
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/runtime/encode.sh::a_token_past_the_embedding_table_is_refused`

<a id="ster-runtime-encode-system-unplaceable"></a>

### `ster.runtime.encode.system-unplaceable`

- **What failed:** encoding a training example
- **Cause:** the example has a system prompt, which only a chat template can place, and this run's chat template is {status}
- **Observed state shown:** system: {system}; chat template: {status}
- **Fix:** train a model whose tokenizer_config.json carries a chat_template with --chat-template auto, or remove the example's system key
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/tuning/runs/examples.sh::a_system_prompt_without_a_chat_template_is_refused`

<a id="ster-runtime-encode-conversation-untemplated"></a>

### `ster.runtime.encode.conversation-untemplated`

- **What failed:** encoding a conversation of several turns
- **Cause:** only the model's chat template knows how turns are delimited, and this run's chat template is {status}
- **Observed state shown:** chat template: {status}
- **Fix:** converse with a model whose tokenizer_config.json carries a chat_template, with --chat-template auto
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/runtime/encode.sh::a_conversation_without_a_chat_template_is_refused`

<a id="ster-runtime-encode-label-unspelled"></a>

### `ster.runtime.encode.label-unspelled`

- **What failed:** finding the token of answer label {label}
- **Cause:** this tokenizer has no single token for {label}, so the model's answer cannot be read from one position
- **Observed state shown:** spellings looked up: {spellings}
- **Fix:** use a model whose vocabulary holds each answer letter as one token; every Llama, Qwen and Mistral vocabulary does
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/runtime/encode.sh::a_label_the_vocabulary_lacks_is_refused`

## `ster.runtime.layers`

check that every layer an artifact or a read names is one of the model's

Started through: run only by the functionalities that use it. Uses: none. Failure catalogue `ster.runtime.layers`: 1 declared cause(s) of its own.

<a id="ster-runtime-layers-layer-outside"></a>

### `ster.runtime.layers.layer-outside`

- **What failed:** reading layer {layer} of the model
- **Cause:** layer {layer} is outside the model's {count} layers
- **Observed state shown:** layers named: {layers}; the model has layers 0 to {last}
- **Fix:** name a layer from 0 to {last}, or use the artifact with the model it was trained on
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/runtime/steer.sh::a_vector_past_the_model_layers_is_refused`

## `ster.runtime.steer`

check that each steering artifact was trained for this model at its width and layers, scale every vector by its strength (per layer when asked), write ablated directions out, keep to the passes asked for, and read a condition that gates steering

Started through: run only by the functionalities that use it. Uses: `ster.runtime.layers`. Failure catalogue `ster.runtime.steer`: 10 declared cause(s) of its own.

<a id="ster-runtime-steer-model-other"></a>

### `ster.runtime.steer.model-other`

- **What failed:** steering {model} with the {trait_name} artifact
- **Cause:** the artifact was trained for model {trained}, current model is {model}
- **Observed state shown:** trained for: {trained}
- **Fix:** steer the model the artifact was trained for, --model {trained}, or train a vector for this one with ster vector train
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/runtime/steer.sh::a_vector_for_another_model_is_refused`

<a id="ster-runtime-steer-width-other"></a>

### `ster.runtime.steer.width-other`

- **What failed:** steering {model} with the {trait_name} artifact
- **Cause:** artifact width {trained} does not match model width {width}
- **Observed state shown:** artifact hidden_size: {trained}; model hidden_size: {width}
- **Fix:** steer the model the artifact was trained for; a vector fits only the width it was trained at
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/runtime/steer.sh::a_vector_of_another_width_is_refused`

<a id="ster-runtime-steer-strength-not-finite"></a>

### `ster.runtime.steer.strength-not-finite`

- **What failed:** scaling the steering vectors
- **Cause:** steering strength {strength} is not finite
- **Observed state shown:** --strength {strengths}
- **Fix:** give every --strength a finite number, such as 4
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/runtime/steer.sh::a_strength_that_is_not_finite_is_refused`

<a id="ster-runtime-steer-strengths-zero"></a>

### `ster.runtime.steer.strengths-zero`

- **What failed:** scaling the steering vectors
- **Cause:** every steering strength is zero, so the vectors would steer nothing
- **Observed state shown:** --strength {strengths}
- **Fix:** give at least one --strength other than zero, or leave --vector out to generate unsteered
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/runtime/steer.sh::strengths_of_zero_are_refused`

<a id="ster-runtime-steer-strength-unreadable"></a>

### `ster.runtime.steer.strength-unreadable`

- **What failed:** reading the steering strength {given}
- **Cause:** {given} is neither a number nor a list of layer:strength pairs
- **Observed state shown:** the part that is not either: {part}
- **Fix:** give one number, such as 4, or layer:strength pairs separated by commas, such as 8:4,9:2
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/runtime/steer.sh::a_strength_that_is_no_number_is_refused`

<a id="ster-runtime-steer-strength-layer-absent"></a>

### `ster.runtime.steer.strength-layer-absent`

- **What failed:** scaling the {trait_name} artifact layer by layer
- **Cause:** --strength names layer {layer}, which the {trait_name} artifact carries no vector at
- **Observed state shown:** the artifact carries layers {layers}
- **Fix:** name only layers the artifact carries, or give one number to scale every layer it carries
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/runtime/steer.sh::a_strength_for_a_layer_the_artifact_lacks_is_refused`

<a id="ster-runtime-steer-ablate-layers-many"></a>

### `ster.runtime.steer.ablate-layers-many`

- **What failed:** writing the {trait_name} direction out of every layer
- **Cause:** --ablate-everywhere takes an artifact of one layer, and the {trait_name} artifact carries {count}
- **Observed state shown:** the artifact carries layers {layers}
- **Fix:** train the direction at one layer (--layers N), or name the artifact with --ablate to write each layer's own direction out at that layer
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/runtime/steer.sh::ablating_everywhere_with_several_layers_is_refused`

<a id="ster-runtime-steer-condition-layer-absent"></a>

### `ster.runtime.steer.condition-layer-absent`

- **What failed:** reading the condition {trait_name} at layer {layer}
- **Cause:** the {trait_name} artifact carries no vector at layer {layer}
- **Observed state shown:** the artifact carries layers {layers}
- **Fix:** name one of the layers the condition artifact carries with --condition-layer
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/runtime/steer.sh::a_condition_at_a_layer_the_artifact_lacks_is_refused`

<a id="ster-runtime-steer-condition-threshold"></a>

### `ster.runtime.steer.condition-threshold`

- **What failed:** reading the condition {trait_name} at layer {layer}
- **Cause:** the condition threshold {threshold} is not a cosine similarity from -1 to 1
- **Observed state shown:** --condition-threshold {threshold}
- **Fix:** give a finite --condition-threshold from -1 to 1, such as 0.1
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/runtime/steer.sh::a_condition_threshold_past_one_is_refused`

<a id="ster-runtime-steer-scope-unknown"></a>

### `ster.runtime.steer.scope-unknown`

- **What failed:** reading which passes steering applies to
- **Cause:** {given} is not a set of positions steering applies to
- **Observed state shown:** --steer-positions {given}; expected one of {expected}
- **Fix:** give --steer-positions all, prompt or generated
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/runtime/steer.sh::an_unknown_steering_scope_is_refused`

## `ster.runtime.generate`

sample a continuation of an encoded prompt within the model's context, with steering artifacts added when given, the logits shaped by top-k, min-p, penalties and biases when asked, and spell the sampled tokens

Started through: run only by the functionalities that use it. Uses: `ster.runtime.encode`, `ster.runtime.steer`. Failure catalogue `ster.runtime.generate`: 6 declared cause(s) of its own.

<a id="ster-runtime-generate-new-tokens-none"></a>

### `ster.runtime.generate.new-tokens-none`

- **What failed:** sampling a continuation
- **Cause:** max_new_tokens must be greater than zero, or there is nothing to sample
- **Observed state shown:** --max-new-tokens {tokens}; the prompt is {prompt} tokens of {model}
- **Fix:** give --max-new-tokens at least 1
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/runtime/generate.sh::no_new_token_is_refused`

<a id="ster-runtime-generate-prompt-too-long"></a>

### `ster.runtime.generate.prompt-too-long`

- **What failed:** sampling a continuation
- **Cause:** the prompt is {tokens} tokens, and this model's context holds fewer than {context}
- **Observed state shown:** prompt: {tokens} tokens; max_position_embeddings: {context}
- **Fix:** shorten the prompt below {context} tokens, or use a model with a longer context
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/runtime/generate.sh::a_prompt_past_the_context_is_refused`

<a id="ster-runtime-generate-temperature-unscalable"></a>

### `ster.runtime.generate.temperature-unscalable`

- **What failed:** sampling a continuation of {model}
- **Cause:** the logits are scaled by 1/temperature in f32, and 1/{temperature} is not a number f32 holds (f32's largest is {largest}), so every scaled logit would be infinite or not a number and no token could be drawn
- **Observed state shown:** --temperature {temperature}; 1/temperature: {scale}
- **Fix:** give --temperature a number of at least f32's smallest normal number, {least}, or 0 to take the most likely token at every step
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/runtime/generate.sh::a_temperature_past_f32_is_refused`

<a id="ster-runtime-generate-unspellable"></a>

### `ster.runtime.generate.unspellable`

- **What failed:** spelling the sampled tokens {tokens}
- **Cause:** the tokenizers library cannot turn the sampled ids back into text: an id lies outside the vocabulary its tokenizer.json holds, or its decoder raised on them
- **Observed state shown:** token ids: {tokens}; the tokenizer holds {vocabulary} tokens; the library answered: {error}
- **Fix:** use the tokenizer.json the checkpoint was published with, unedited
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/runtime/generate.sh::tokens_the_tokenizer_cannot_spell_are_refused`

<a id="ster-runtime-generate-sampling-setting"></a>

### `ster.runtime.generate.sampling-setting`

- **What failed:** sampling a continuation
- **Cause:** {setting} {value} is not {bound}, and the sampler takes no other
- **Observed state shown:** {setting} {value}
- **Fix:** give {setting} {example}
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/runtime/sampling.sh::a_sampling_setting_out_of_range_is_refused`

<a id="ster-runtime-generate-bias-token-past"></a>

### `ster.runtime.generate.bias-token-past`

- **What failed:** biasing the logits of the tokens a request names
- **Cause:** logit_bias names token {token}, and this model's tokens are 0 to {last}
- **Observed state shown:** logit_bias gives token {token} the bias {bias}; vocabulary of {vocabulary} tokens
- **Fix:** name only token ids from 0 to {last} in logit_bias
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/serve/sampling.sh::a_bias_on_a_token_past_the_vocabulary_is_refused`

## `ster.runtime.vectors`

pair every --vector with the --strength in its place and read each steering artifact, before any weight is mapped

Started through: run only by the functionalities that use it. Uses: `ster.steering.artifact`. Failure catalogue `ster.runtime.vectors`: 1 declared cause(s) of its own.

<a id="ster-runtime-vectors-strengths-unpaired"></a>

### `ster.runtime.vectors.strengths-unpaired`

- **What failed:** pairing each --vector with its --strength
- **Cause:** every --vector needs its own --strength, and this run gave {vectors} vector(s) and {strengths} strength(s); Ster assumes no steering scale
- **Observed state shown:** --vector given {vectors} time(s), --strength {strengths} time(s)
- **Fix:** give one --strength after each --vector, in the same order
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/runtime/generate.sh::a_vector_without_its_strength_is_refused`

## `ster.generate`

read every steering artifact and the system turn before any weight, load the model with its adapter when one is named, and sample a continuation of each prompt

Started through: `ster generate`, `ster request generate`. Uses: `ster.runtime.vectors`, `ster.prompts`, `ster.model.load`, `ster.runtime.encode`, `ster.runtime.generate`, `ster.cert.clamp`, `ster.file`, `ster.grammar`, `ster.tune.reft`. Failure catalogue `ster.generate`: 1 declared cause(s) of its own.

<a id="ster-generate-system-empty"></a>

### `ster.generate.system-empty`

- **What failed:** reading the system turn {path}
- **Cause:** the file holds no text, so there is no system turn to give the model
- **Observed state shown:** --system {path}: {bytes} bytes of whitespace
- **Fix:** write the system turn into {path}, or leave --system out
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/runtime/generate.sh::an_empty_system_turn_is_refused`

## `ster.grammar`

compile a JSON schema or a pattern to an automaton over characters, and at every draw leave only the tokens whose text keeps the answer inside it, an end of sequence only once the answer is whole

Started through: run only by the functionalities that use it. Uses: none. Failure catalogue `ster.grammar`: 5 declared cause(s) of its own.

<a id="ster-grammar-pattern-unreadable"></a>

### `ster.grammar.pattern-unreadable`

- **What failed:** reading the pattern {pattern}
- **Cause:** {why} at character {at}
- **Observed state shown:** {pattern}
- **Fix:** write the pattern with literals, ., classes such as [a-z] and [^"], \d \w \s and their capitals, groups (...) and (?:...), |, and the repeats *, +, ? and {n,m}; backreferences and lookaround have no token mask
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/runtime/grammar.sh::an_unreadable_pattern_is_refused`

<a id="ster-grammar-schema-unsupported"></a>

### `ster.grammar.schema-unsupported`

- **What failed:** reading the JSON schema
- **Cause:** {keyword} at {path} {why}
- **Observed state shown:** {path}: {value}
- **Fix:** constrain the answer with type, properties, required, items, minItems, maxItems, enum, const, minLength, maxLength, pattern, anyOf, oneOf and local $ref, and check what the schema leaves out on the answer; a value of any shape (true, no type, no items, json_object, a tool without parameters) nests as deep as the host declares in STER_JSON_DEPTH
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/runtime/grammar.sh::a_schema_keyword_without_a_mask_is_refused`

<a id="ster-grammar-schema-malformed"></a>

### `ster.grammar.schema-malformed`

- **What failed:** reading the JSON schema
- **Cause:** {path} is {value}, and it must be {expected}
- **Observed state shown:** {path}: {value}
- **Fix:** give {path} as {expected}
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/runtime/grammar.sh::a_malformed_schema_is_refused`

<a id="ster-grammar-grammar-too-large"></a>

### `ster.grammar.grammar-too-large`

- **What failed:** compiling the grammar {pattern}
- **Cause:** its repeats unroll to more than {limit} states, more than a state index names
- **Observed state shown:** more than {limit} states
- **Fix:** bound the repeats lower, or leave a bound open (* or {n,}) instead of spelling a large one out
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/runtime/grammar.sh::a_pattern_past_the_state_limit_is_refused`

<a id="ster-grammar-tool-undeclared"></a>

### `ster.grammar.tool-undeclared`

- **What failed:** forcing the tool call {name}
- **Cause:** tool_choice names the function {name}, and the request's tools declare {declared}
- **Observed state shown:** tool_choice: {name}; tools: {declared}
- **Fix:** name one of the functions the request declares in tools, or declare {name} there
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/serve/structured.sh::a_forced_tool_the_request_lacks_is_refused`

## `ster.runtime.engine`

sample many continuations through one engine: rows admitted as rows finish, their keys and values in a declared pool of blocks shared by rows of one prompt

Started through: run only by the functionalities that use it. Uses: `ster.runtime.generate`. Failure catalogue `ster.runtime.engine`: 3 declared cause(s) of its own.

<a id="ster-runtime-engine-rows-none"></a>

### `ster.runtime.engine.rows-none`

- **What failed:** declaring the generation engine
- **Cause:** the engine samples at least one continuation per forward pass
- **Observed state shown:** {flag} {rows}
- **Fix:** give {flag} at least 1
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/serve/serve.sh::no_batch_row_is_refused_before_the_model_loads`

<a id="ster-runtime-engine-pool-empty"></a>

### `ster.runtime.engine.pool-empty`

- **What failed:** declaring the generation engine's key-value pool
- **Cause:** the key-value pool holds blocks of tokens, so it needs at least one block of at least one token
- **Observed state shown:** --kv-block-tokens {block_tokens}; --kv-blocks {blocks}
- **Fix:** give --kv-block-tokens and --kv-blocks each at least 1
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/serve/serve.sh::an_empty_pool_is_refused_before_the_model_loads`

<a id="ster-runtime-engine-request-unfit"></a>

### `ster.runtime.engine.request-unfit`

- **What failed:** admitting a continuation of {prompt} prompt tokens to the generation engine
- **Cause:** its prompt and its longest continuation span {need} blocks of {block_tokens} tokens, and the whole pool holds {blocks}, so it could never be admitted
- **Observed state shown:** prompt: {prompt} tokens; up to {sampled} sampled; --kv-block-tokens {block_tokens}; --kv-blocks {blocks}
- **Fix:** give --kv-blocks at least {need}, larger --kv-block-tokens, or ask for fewer tokens
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/serve/serve.sh::a_request_no_pool_could_hold_is_refused`

## `ster.serve`

load one model, with its adapter when one is named and the adapters requests choose by name beside it, and answer OpenAI-style chat and text completion requests over HTTP through the generation engine, and the token-level sample, score and weights requests of distributed RL

Started through: `ster serve`. Uses: `ster.model.load`, `ster.runtime.encode`, `ster.runtime.generate`, `ster.runtime.engine`, `ster.grammar`. Failure catalogue `ster.serve`: 13 declared cause(s) of its own.

<a id="ster-serve-listen-unbound"></a>

### `ster.serve.listen-unbound`

- **What failed:** listening for generation requests at {address}
- **Cause:** this machine would not bind the address: it is not one of this machine's, or another program holds its port
- **Observed state shown:** --listen {address}; the system answered: {error}
- **Fix:** give --listen an address of this machine with a free port, such as its loopback address and a port nothing else listens on
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/serve/serve.sh::an_address_this_machine_lacks_is_refused`

<a id="ster-serve-request-unreadable"></a>

### `ster.serve.request-unreadable`

- **What failed:** reading a generation request to {route}
- **Cause:** the request is not the HTTP request with a JSON object body {route} takes: {error}
- **Observed state shown:** {bytes} bytes of body
- **Fix:** send an HTTP/1.1 POST with Content-Length and a JSON object holding {required}
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/serve/serve.sh::a_body_that_is_not_json_is_refused`

<a id="ster-serve-route-unknown"></a>

### `ster.serve.route-unknown`

- **What failed:** answering {method} {path}
- **Cause:** the server answers POST /v1/chat/completions, POST /v1/completions, POST /v1/embeddings, GET /v1/models, POST /v1/ster/sample, POST /v1/ster/score and POST /v1/ster/weights, and nothing else
- **Observed state shown:** {method} {path}
- **Fix:** send the request to one of those seven routes
- **Code:** `not_found`, exit 1; retrying unchanged will not help
- **Test:** `tests/serve/serve.sh::an_unknown_route_is_refused`

<a id="ster-serve-field-unsupported"></a>

### `ster.serve.field-unsupported`

- **What failed:** reading a generation request to {route}
- **Cause:** {field} asks for {what}, which this server does not do, and answering without it would not be the answer asked for
- **Observed state shown:** {field}: {value}
- **Fix:** leave {field} out of the request
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/serve/serve.sh::a_request_for_echo_is_refused`

<a id="ster-serve-body-too-large"></a>

### `ster.serve.body-too-large`

- **What failed:** reading a generation request to {path}
- **Cause:** its body is {bytes} bytes, more than the {limit} bytes this server reads
- **Observed state shown:** Content-Length: {bytes}; --max-body-bytes {limit}
- **Fix:** send a body of at most {limit} bytes, or start the server with a larger --max-body-bytes
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/serve/serve.sh::a_body_past_the_limit_is_refused`

<a id="ster-serve-tokens-unfit"></a>

### `ster.serve.tokens-unfit`

- **What failed:** reading the token ids of a request to {route}
- **Cause:** {place} {found}, and this model reads ids 0 to {last} in sequences of at most {context} positions
- **Observed state shown:** {place}: {found}
- **Fix:** send ids the model's own tokenizer produced, in sequences its context holds
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/serve/serve.sh::a_token_past_the_vocabulary_is_refused`

<a id="ster-serve-weights-token-unset"></a>

### `ster.serve.weights-token-unset`

- **What failed:** guarding the weights route with the bearer in {variable}
- **Cause:** --weights-token-env names {variable}, and the environment holds no bearer under it, so no request could prove it may replace the served weights
- **Observed state shown:** --weights-token-env {variable}; {variable} is {state}
- **Fix:** export {variable} holding the bearer the trainer sends, or leave --weights-token-env out so every weights request is refused
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/serve/serve.sh::a_weights_bearer_variable_left_unset_is_refused`

<a id="ster-serve-weights-unguarded"></a>

### `ster.serve.weights-unguarded`

- **What failed:** replacing the served weights
- **Cause:** this server was started without --weights-token-env, so no bearer can prove a request may replace its weights, and it refuses every one
- **Observed state shown:** POST /v1/ster/weights; --weights-token-env not given
- **Fix:** start the server with --weights-token-env naming a variable that holds the bearer, and send it as Authorization: Bearer
- **Code:** `auth`, exit 1; retrying unchanged will not help
- **Test:** `tests/serve/serve.sh::a_server_without_a_weights_bearer_refuses_every_weights_request`

<a id="ster-serve-weights-unauthorized"></a>

### `ster.serve.weights-unauthorized`

- **What failed:** replacing the served weights
- **Cause:** the request's Authorization {state}, and only the bearer in {variable} may replace the served weights
- **Observed state shown:** Authorization {state}
- **Fix:** send Authorization: Bearer with the value {variable} held when the server started
- **Code:** `auth`, exit 1; retrying unchanged will not help
- **Test:** `tests/serve/serve.sh::a_weights_request_without_the_bearer_is_refused`

<a id="ster-serve-weights-version-stale"></a>

### `ster.serve.weights-version-stale`

- **What failed:** replacing the served weights with policy version {version}
- **Cause:** the served weights are already policy version {current}, and a replacement must carry a later one, so that every answer's version names one set of weights
- **Observed state shown:** version: {version}; served: {current}
- **Fix:** send a version above {current}
- **Code:** `refused`, exit 1; retrying unchanged will not help
- **Test:** `tests/serve/serve.sh::a_weights_version_not_above_the_served_one_is_refused`

<a id="ster-serve-lora-unreadable"></a>

### `ster.serve.lora-unreadable`

- **What failed:** reading the served adapter {given}
- **Cause:** a served adapter is the name requests choose it by and its path, name=path, and {given} {why}
- **Observed state shown:** --lora {given}
- **Fix:** give each served adapter as name=path, such as --lora calm=calm-adapter.json
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/serve/adapters.sh::a_served_adapter_without_its_name_is_refused`

<a id="ster-serve-lora-name-taken"></a>

### `ster.serve.lora-name-taken`

- **What failed:** serving the adapter {path} as {name}
- **Cause:** {name} already names {taken}, and a request's model must choose one set of weights
- **Observed state shown:** --lora {name}={path}; {name} is {taken}
- **Fix:** give every served adapter a name of its own, other than the served model's id {model}
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/serve/adapters.sh::a_served_adapter_name_given_twice_is_refused`

<a id="ster-serve-lora-vision"></a>

### `ster.serve.lora-vision`

- **What failed:** serving the adapter {path}
- **Cause:** it adapts the vision module {module}, and a request chooses an adapter set for the decoder's passes only; the image path keeps the adapters the model was loaded with
- **Observed state shown:** {path} adapts {module}
- **Fix:** serve an adapter trained on the decoder alone, or load this one with --adapter
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/serve/adapters.sh::a_served_adapter_on_the_vision_tower_is_refused`
