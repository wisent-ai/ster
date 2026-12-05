# Unreleased: chat templates, encoding, devices, generation and steering

Part of the [changelog](../../../../CHANGELOG.md).

- **The Wisent chat format** ([chat-format](../../../guide/models/chat-format.md)):
  ChatML turns with role tokens, Hermes tool calls and `<think>` reasoning,
  its template published as `docs/examples/wisent-chat/chat_template.jinja`
  (Zrodlo's `model init` writes the same bytes).
  - Templates render turns with their parts: `Template::render_turns`
    hands a template `reasoning_content` and OpenAI-shaped `tool_calls`
    (arguments an object) as Transformers does, beside `tools`; an
    assistant message in the format's markup is rendered as its parts
    everywhere a `Message` is. `tojson` is now Transformers'
    (`", "`/`": "` separators, no HTML escapes) for every template.
  - `ster::chat::parse_completion` reads a sampled turn into content,
    reasoning and tool calls; a malformed call stays in the content and a
    `Fault` names it (`tool-call-unclosed`, `tool-call-not-json`,
    `tool-call-not-a-call`). `Runtime::encode_turns`,
    `Runtime::encode_dialogue`, `Runtime::spell_turn` and `spell_kept`
    are new.
  - `ster serve` takes `tools`, `tool_choice` and earlier `tool_calls`,
    `reasoning_content` and `tool` messages, and answers each chat choice
    with `reasoning_content`, `tool_calls` and `finish_reason`
    `tool_calls`, whole and streamed; a template that reads no tools
    refuses them (`field-unsupported`).
  - What leaves Ster to be judged — environment posts, `--reward`
    scorers, reward models, the simulated user — reads each assistant turn
    as `ster::chat::judged`: final content only, reasoning removed, calls
    as their JSON text; tool results post as the user's turn.
  - New causes: `ster.chat.template.turns-unstable` and
    `reasoning-loss-unknown`. Tests: `tests/chat/{format,turns,examples,judged}.rs`,
    `tests/chat/template.sh`.
- `ster.chat.template` splits what used to be one sentence per site: a
  template list without a default (naming the listed names), an entry
  without template text, a template that refuses the turns
  (`raise_exception`, `render-refused`) apart from one calling a method the
  renderer lacks (`render-failed`, with the error kind and line), and a
  template that does not parse (with its line).
- Encoding text declares how it fails (`ster.runtime.encode`,
  `docs/guide/errors/runtime.md`): a blank prompt (now exit 2), text the
  tokenizer turns into no tokens or refuses, a system prompt without a chat
  template, a conversation without one, and an answer label the vocabulary
  has no token for. The unreachable empty-completion and two-token checks of
  `encode_example` are gone. `tests/runtime/encode.sh` provokes each.
- Choosing the device and precision (`ster.runtime.device`): an unknown word
  and bf16 on the cpu exit 2, a device this build lacks exits 1;
  steering (`ster.runtime.steer`, `.layers`): an artifact for another model
  or width, a layer past the model, a strength not finite or all zero;
  sampling (`ster.runtime.generate`): a zero token budget (exit 2), a prompt
  past the context; and `ster generate` (`ster.generate`): a --vector
  without its --strength, now checked before any artifact is read, and a
  system turn or an answers file that cannot be read or written.
  `tests/runtime/device.sh`, `steer.sh` and `generate.sh` provoke them.
  The steering half of `GenerationOptions` and the artifact argument of
  `Runtime::generate`, `sample` and `sample_tokens`, which no caller
  passed, are gone; the steering plan moves to `runtime/infer/steer.rs`.
- A steering artifact declares how it fails (`ster.steering.artifact`,
  `docs/guide/errors/steering.md`): missing, unreadable, an adapter sidecar
  in its place, not an artifact, another schema or product, no vectors, a
  vector of another width or not finite, and an output that cannot be
  written; `ster vector inspect` and `compare` no longer rewrap them.
  `tests/steering/artifact.sh` provokes each. The artifact code is in
  `src/runtime/artifact.rs`.
- Invariants of the decoder and the runtime that no input reaches (a
  batched forward's shape, a forward without logits, activations at layers
  not asked for) are assertions instead of refusals a run could not cause.
- A checkpoint's chat template declares how it fails (`ster.chat.template`,
  `docs/guide/errors/chat.md`): an unknown `--chat-template` word (exit 2),
  a template file that cannot be read, a `chat_template` of no known form, a
  template writing a token the config does not declare, one that does not
  parse or raises while rendering, and one whose rendering hides where the
  completion starts. A template refused at load used to reach the run that
  applied it as a sentence only; it now reaches it as its declared cause.
  `tests/chat/template.sh` provokes each.
- A computation Candle refuses is declared by the variant of Candle's error,
  never its words (`ster.tensor`, `docs/guide/errors/tensor.md`): the
  accelerator refusing it (out of memory or a driver failing, exit 69), a
  kernel without the weights' dtype, tensors Ster built that do not fit, a
  view a kernel does not take, a gradient through an inference kernel, a
  tensor file Candle cannot read, and an error Candle raises as a message.
  A site that knows its step names it; a `?` no site declared is declared
  when the command ends, its step the context the error carries, so no
  Candle error reaches the reader undeclared.
- `ster vector score`, the decision read and the whole-sequence passes
  refuse a passed row of no tokens, activations read at other layers than
  asked and per-token states of another count through declared causes
  (`ster.model.decoder.rows-empty`, `activations-unrequested`,
  `positions-unkept`), where they stopped the run on an assertion.
- `--precision bf16 --device cpu` names the model it would have read.
- A Hugging Face `--model` downloads into `$HF_HOME/hub` when `HF_HOME` is
  set, and from `HF_ENDPOINT` when that is: the hub client is built from the
  environment (`ApiBuilder::from_env`) instead of hf-hub's bare `Api::new`,
  which always wrote to `~/.cache/huggingface/hub`. A Stado job that names
  its own `HF_HOME` keeps its downloads inside its own directory.
- The release declares two CUDA platforms, each the same build with the
  `cuda` feature for one compute capability: `linux-amd64-cuda-hopper`
  (9.0: H100, H200, GH200) and `linux-amd64-cuda-blackwell` (12.0: GeForce
  RTX 50 series, RTX PRO Blackwell). Candle's kernel build compiles for one
  arch-specific target (`compute_90a`, `compute_120a`), whose code NVIDIA
  documents as neither forward nor backward compatible, so each binary runs
  on its own capability only; B200/GB200 (10.0), B300/GB300 (10.3) and GB10
  (12.1) are served by neither. Each build refuses when the builder's `nvcc`
  does not list its `compute_90` or `compute_120`, instead of falling back
  to another capability, and when the builder names no host compiler in
  `NVCC_CCBIN` or one nvcc does not accept (`tests/release/cuda.sh`); it
  needs `nvcc` on the builder and the CUDA runtime where it starts.
  Installing either takes Stado's release installer reading the GPU's
  compute capability; this release is landed only after the Stado change
  that adds it. `linux-amd64` stays
  CPU-only, and `darwin-arm64` is now built with `metal`, so the Mac release
  computes on the GPU with `--device metal`.
- `--device cuda:N` opens the CUDA device at ordinal `N`, as the driver
  counts the devices the process sees; `cuda` stays the first. It is read
  wherever `--device` is (every command that loads a model, `pairs
  synthesize --generator local`, and the request bodies' `device`). An
  ordinal that is no whole number is `ster.runtime.device.ordinal-invalid`
  (exit 2), provoked by `tests/runtime/device.sh`.
- `--vector` without its `--strength` is declared by `ster.runtime.vectors`,
  which `ster generate`, `ster decide` and `ster decisions benchmark` use;
  its sentence is unchanged, its anchor is now
  `ster-runtime-vectors-strengths-unpaired`.
- The generation engine (`Runtime::engine`): continuations submitted at any
  time take a row the moment one is free instead of waiting for a batch to
  finish, and their keys and values live in a paged pool of fixed-size
  blocks declared up front. Requests with one prompt share its prompt pass
  and its blocks, copying the prompt's last block only when they write into
  it; a request is admitted only once its longest continuation's blocks can
  be promised, waits in line otherwise, and is refused when no pool of the
  declared size could hold it (`ster.runtime.engine.request-unfit`). A pool
  or a width of zero is refused (`pool-empty`, `rows-none`).
  `Runtime::sample_batch` runs through it and draws what it drew before
  for every seed.
- `ster serve --model … [--adapter …] --listen <ADDRESS>` answers
  OpenAI-style `POST /v1/chat/completions`, `POST /v1/completions` and
  `GET /v1/models` over HTTP through that engine (`--batch-rows`,
  `--kv-block-tokens`, `--kv-blocks`, `--max-body-bytes`), each request's
  `max_tokens`, `temperature`, `top_p`, `seed` and `n` its own or the
  server's declared ones. `stop` ends a choice once its text holds a stop
  text and cuts it from the answer; `stream: true` answers with OpenAI's
  server-sent chunks, one per token that settled text, whole characters
  only, then `data: [DONE]`; chat `image_url` parts (data URLs or local
  paths) fill the image tokens of the request's own prompt pass. A body
  past `--max-body-bytes` is refused with 413 (`body-too-large`) before it
  is kept; `tools` and earlier `tool_calls` are refused with 400 until the
  chat format reads calls back, as are `logprobs`, `echo` and `suffix`; an
  unreadable body is 400, another route 404, an address this machine will
  not bind refused before any request (`ster.serve`,
  docs/guide/start/serve.md).
- The engine's continuations end at stop texts too (`Submission::stops`,
  their text cut where one starts, `Finish::Stop`), report every token
  drawn per step for streaming (`Stepped::drawn`), and carry per-request
  image features into their own prompt pass (`Submission::images`);
  requests share a prompt pass only with the very same features.
  `Runtime::sample_batch` takes `Submission`s.
- `ster serve` answers distributed RL in token ids: `POST /v1/ster/sample`
  draws `n` continuations of `tokens` with each token's log-probability at
  its temperature (`Finished::logprobs`; `top_p`, `stop` and `stream`
  refused), `POST /v1/ster/score` answers the log-probabilities of given
  sequences from a position on (`Runtime::token_logprobs`), and
  `POST /v1/ster/weights` swaps the served weights atomically — the engine
  drained, the replacement loaded beside them and put in place only once
  it loads — under a new policy version that every answer, the model list
  included, names. The weights route needs `--weights-token-env VAR`'s
  bearer: refused with 403 without the flag (`weights-unguarded`), 401
  without the bearer (`weights-unauthorized`), 409 for a version not
  above the served one (`weights-version-stale`); an unset variable is
  refused at start (`weights-token-unset`), and an id past the vocabulary
  or a sequence past the context on either token route
  (`tokens-unfit`). A streamed request of `n` > 1 streams each choice by
  its index, tested over a real socket (src/serve/tests).

- `ster serve` steers: `--vector`/`--strength`, `--ablate`,
  `--ablate-everywhere` and `--steer-positions` set its default steering,
  and a request's own `steering` object (vectors with a strength or
  per-layer strengths, ablations, positions and a condition) replaces it
  for that request; every answer says how it was steered. The engine
  groups cohorts by plan (`Submission::steering`). `logprobs` are answered
  in OpenAI's chat and text shapes, whole and streamed, instead of being
  refused; `/v1/embeddings` answers unit-length mean states. The engine
  keeps a finished prompt's whole blocks and lends them to a later prompt
  that begins with the same tokens under the same plan (prefix caching),
  giving the least recently used back when a row needs room.
  `tests/serve/serve.sh`, `tests/serve/steering.sh`. Not built or run here.

- Sampling beyond temperature and top-p: `--top-k`, `--min-p`,
  `--repetition-penalty`, `--frequency-penalty`, `--presence-penalty` and
  `--stop` on `ster generate` and the generate request, the same fields and
  `logit_bias` on `ster serve` (`ster.runtime.generate`
  `sampling-setting`, `bias-token-past`, `tests/runtime/sampling.sh`,
  `tests/serve/sampling.sh`); `generate --prompts --batch-rows` samples a
  set through the engine. Constrained decoding: `generate --json-schema`
  and `--regex`, `response_format` (`json_object`, `json_schema`, Ster's
  `regex`) and a forcing `tool_choice` (`required` or one named function)
  on the server, each a token mask over an automaton the schema or pattern
  compiles to (`ster.grammar`, `tests/runtime/grammar.sh`,
  `tests/serve/structured.sh`). A value of any shape (`json_object`, a
  tool without `parameters`, an untyped schema value) nests as deep as the
  host declares in `STER_JSON_DEPTH`, and is refused when none is declared;
  a pattern is refused only past the states a `u32` state index names.
  `ster serve --lora name=path` serves
  adapters a request's `model` chooses, each a model in `/v1/models`, rows
  of different adapters stepping in different passes over one base
  (`tests/serve/adapters.sh`). Not built or run here.
- Removed the unit tests that ran inside the library: the `#[cfg(test)]`
  modules in src/distributed, src/serve and
  src/distributed/parallel/probe.rs, and the `tests/` files `#[path]`
  pulled into it (cert receipt, vision tower and preprocessing, image
  placement, tuning images and vision adapters, remote rollout ranks).
  The test contract refuses tests inside production code, and these drove
  internals against fakes, not the built binary. Every cause they named
  as its test is now listed in `tests/errors/untested.json` until a
  binary-driven test replaces it. Not built or run here.
