# Serving a model

Part of the [CLI](cli.md). `ster serve` loads one model — with a LoRA
adapter from `ster tune sft` or `ster tune grpo` when `--adapter` names
one — and answers OpenAI-style requests over HTTP, so anything that talks
to an OpenAI-compatible endpoint can talk to a model Ster trained.

```text
ster serve --model <MODEL> [--adapter <ADAPTER>] --listen [::1]:8080
           --batch-rows <N> --kv-block-tokens <TOKENS> --kv-blocks <N>
           --max-new-tokens <N> --temperature <T> --seed <SEED> --max-body-bytes <BYTES>
           [--top-p <P>] [--chat-template auto|off] [--precision f32|f16|bf16]
           [--vector <VECTOR> --strength <S|L:S,L:S>]... [--ablate <VECTOR>]...
           [--ablate-everywhere <VECTOR>]... [--steer-positions all|prompt|generated]
           [--weights-token-env <VARIABLE>]
```

## Routes

| Route | Body | Answer |
| --- | --- | --- |
| `POST /v1/chat/completions` | `messages`: `[{"role", "content"}]`, the content text or a list of `{"type": "text", "text"}` and `{"type": "image_url", "image_url": {"url"}}` parts | `chat.completion`, each choice's `message` and `finish_reason` |
| `POST /v1/completions` | `prompt`: one text, or a list holding one | `text_completion`, each choice's `text` and `finish_reason` |
| `GET /v1/models` | none | the one model served, with its `policy_version` |
| `POST /v1/embeddings` | `input`: one text or a list of texts; Ster's own `layer` | `list` of `embedding` objects, each the unit-length mean of the text's states |
| `POST /v1/ster/sample` | `tokens`: token ids; `n`, `max_tokens`, `temperature`, `seed` | `ster.sample`: each continuation's `tokens`, `logprobs` and `finish_reason` |
| `POST /v1/ster/score` | `sequences`: `[{"tokens", "from"}]`; `temperature` | `ster.score`: each sequence's `logprobs` from `from` on |
| `POST /v1/ster/weights` | `version`; `model` and/or `adapter` paths; `Authorization: Bearer` | `ster.weights`: `previous_version` and `policy_version` |

Every answer names the `policy_version` of the weights that produced it:
0 for the weights the server started with, then the version of the last
weights swap ([distributed RL](#distributed-rl)).

Both completion routes take `max_tokens` (or `max_completion_tokens`),
`temperature`, `top_p`, `seed`, `n`, `stop` and `stream`; a field left out
takes the server's `--max-new-tokens`, `--temperature` and `--top-p`, and
`n` one choice. Without a `seed`, each choice takes `--seed` advanced by
one per choice the server has drawn; with one, choice `i` takes
`seed + i`, so a request with a seed is answered with the tokens `ster
generate` draws for that seed. A chat request is rendered by the model's
chat template and refused without one; a text request is encoded as raw
text. `finish_reason` is `stop` at an end of sequence or a stop text and
`length` at the token budget or the model's context; `usage` counts prompt
and sampled tokens.

`stop` is one text or a list of them: a choice ends once its text holds
one, and its answer ends where that text starts, as OpenAI answers it.

`stream: true` answers with server-sent events in OpenAI's chunk shape: a
`chat.completion.chunk` (or `text_completion`) per sampled token that
settled new text — the first chat chunk naming the assistant's role —
then a last chunk per choice with its `finish_reason`, a usage chunk when
`stream_options.include_usage` is true, and `data: [DONE]`. Each chunk is
the text the whole decode settled since the one before: bytes of a
character not wholly sampled yet, text the next token could still change,
and a tail a stop text could begin with wait for a later chunk, so the
chunks put together are exactly the unstreamed answer.

Images go in a chat message as `image_url` parts: a `data:<type>;base64,…`
URL or a local path (`file://` optional). They are preprocessed as the
checkpoint states, their image tokens placed before the conversation, and
their features fill those tokens in the request's own prompt pass, which
every choice of the request shares; a model without a vision tower refuses
them (`ster.model.vision.absent`), and an `http(s)://` address is refused,
since the server fetches nothing.

A chat request may declare `tools` (`tool_choice` `auto`, or `none` to
drop them; `required` or `{"type": "function", "function": {"name": …}}`
holds the answer to one call, as structured output below holds it) and
carry earlier assistant
`tool_calls`, their `reasoning_content`, and `tool` messages answering
them; all are rendered through the model's chat template as Transformers'
`apply_chat_template` hands them ([chat-format](../models/chat-format.md)).
A model whose template reads no `tools` refuses them with HTTP 400, as
does a text completion. Each chat choice is read back by the chat format's
parser: its reasoning is answered as `reasoning_content`, its calls as
OpenAI's `tool_calls` (ids `call-<answer id>-<choice>-<n>`, arguments a
JSON string) with `finish_reason` `tool_calls`, and a block that is no
call stays in `content` as written. Streamed, the reasoning and the
content arrive as `reasoning_content` and `content` deltas as they grow,
and the calls whole in the choice's last chunk, each with its `index`.
`echo` and `suffix` are refused (`ster.serve.field-unsupported`), because
an answer sampled without them is not the answer asked for.

`logprobs` are answered as OpenAI answers them. A chat request's
`logprobs: true` gives each choice `logprobs.content`, one
`{token, logprob, bytes}` per sampled token, with `top_logprobs` (0 to 20)
of its most likely alternatives under `top_logprobs`; a text request's
`logprobs: N` (0 to 5) gives `tokens`, `token_logprobs`, `top_logprobs`
and `text_offset`. Each log-probability is the log-softmax of the logits
divided by `temperature`, before any `top_p` cut (at temperature zero, of
the logits themselves). Streamed, every chunk
carries the log-probabilities of the tokens whose text it settles, so the
chunks put together hold every token's once. `top_logprobs` without
`logprobs: true`, or a count past OpenAI's bounds, is refused with 400.

`/v1/embeddings` answers each input text with the mean of its states after
the model's final norm, made unit-length, or after the decoder layer
Ster's own `layer` field names; the texts are read through the served
weights (a swap included) between two engine steps.

Beside `temperature` and `top_p` a request may give `top_k`, `min_p`,
`repetition_penalty`, `frequency_penalty`, `presence_penalty` and
`logit_bias` (token ids to a number from -100 to 100), each as OpenAI and
Transformers define it; a token past the vocabulary or a setting out of
its range is refused with 400 (`ster.runtime.generate`).

Structured output: `response_format` `{"type": "json_object"}` holds every
choice to a JSON object, `{"type": "json_schema", "json_schema": {"schema":
…}}` to the compact JSON the schema admits, and Ster's `{"type": "regex",
"pattern": …}` to text the pattern matches whole; a forcing `tool_choice`
holds it to one `<tool_call>` block whose arguments the function's
`parameters` admit. At every draw the tokens whose text would leave the
answer outside the grammar are masked out, and the answer may end only
once it is whole. A schema keyword no mask enforces (numeric bounds,
`format`, `not`, …) is refused rather than ignored (`ster.grammar`). A value
of any shape — `json_object`, a tool declared without `parameters`, `true`,
a schema with no `type` or an array with no `items` — nests as many arrays
or objects deep as the host declares in `STER_JSON_DEPTH`; unbounded
nesting is not regular, so a host that declares no depth has it refused.

Ster's `monitor` (`{"vector": path, "layer": n}`) answers each choice with
its tokens' scores along the artifact's direction at that layer, as the
steered model read them; a streamed request is refused it.

`--lora name=path`, repeated, serves adapters beside the model: a request
whose `model` is a name is sampled under that adapter, any other under the
model as loaded, and `/v1/models` lists each name with the served model as
its `parent`. Rows of different adapters step in different passes over the
one base, and a weights swap loads every adapter onto the new weights.

## Steering

`--vector`/`--strength`, `--ablate`, `--ablate-everywhere` and
`--steer-positions` set the server's default steering, read and checked as
`ster generate` reads them ([composing steering](../steering/README.md#composing-steering)),
before the address is bound. A completion request may carry its own
instead, under Ster's `steering` field, which replaces the default for that
request:

```json
{"steering": {"vectors": [{"vector": "calm.json", "strength": 4},
                          {"vector": "formal.json", "layer_strengths": {"8": 2, "9": 1}}],
              "ablate": ["refusal.json"], "ablate_everywhere": [],
              "steer_positions": "generated",
              "condition": {"vector": "topic.json", "layer": 6, "threshold": 0.2, "below": false}}}
```

Every answer and chunk of a steered request says how it was steered:
`steering: {"source": "server", "applied": true}` under the default, or
`{"source": "request", "applied", "steer_positions"}` under its own, with
`condition: {layer, similarity, threshold, below, holds}` when it has one
(read on the prompt; `applied` is false when it does not hold). Requests
under different plans are sampled in different cohorts, so one request's
steering never reaches another's rows. A request's artifact that does not
fit the model is refused with 400 and the steering refusal; a weights swap
the server's default steering does not fit is refused the same way and
leaves the served weights as they were.

A body longer than `--max-body-bytes` is
refused with HTTP 413 before it is kept (`body-too-large`), a body that is
not the JSON its route takes with 400 (`request-unreadable`), any other
route with 404 (`route-unknown`), and an address this machine will not
bind before the model is asked anything (`listen-unbound`).

## Distributed RL

A trainer that samples its rollouts through a server of the policy it
trains (`ster tune grpo --rollout-server`) talks to it in token ids, so
what it scores and steps on is exactly what was drawn.

`POST /v1/ster/sample` continues `tokens` `n` times (one by default),
each continuation sampled through the engine like a completion and seeded
the same way, and answers each continuation's token ids, the
log-probability of each token at the temperature it was drawn at, and its
`finish_reason`. Each is drawn from the whole distribution: `top_p` and
`stop` are refused (`field-unsupported`), since the log-probabilities
answered would not describe what a nucleus cut or a stop text draws, and
so is `stream`, since a sample is answered whole. At temperature 0 a
token is the most likely one and its log-probability is answered as 0.

`POST /v1/ster/score` answers, for each sequence, the log-probability of
each of its tokens from position `from` on after the tokens before it,
`log_softmax(logits / temperature)`: one whole-sequence pass through the
served weights between two steps of the engine, which a sampled
continuation's log-probabilities match but for the rounding of a whole
pass against a cached decode. `from` is at least 1 and below the
sequence's length, and `temperature` above 0. An id past the vocabulary,
or a sequence longer than the model's context, is refused on either route
(`tokens-unfit`).

`POST /v1/ster/weights` replaces the served weights: `model` loads another
checkpoint (at its default revision), `adapter` attaches an adapter to the
model named or to the one the server started with, each with the device,
precision, chat template and attention tiles of the server's flags. The
swap is atomic. The server stops taking requests, samples the ones it
holds to their end with the weights they started with, loads the
replacement beside the served weights, and puts it in their place only
once it loaded and an engine can sample it; the requests sent meanwhile
are then sampled with it. So every answer's tokens were drawn by the one
set of weights its `policy_version` names, and a replacement that fails to
load is refused with 400, the served weights and their version left as
they were. While it loads, both sets are in memory.

The route is guarded by a bearer. A server started without
`--weights-token-env` refuses every weights request with 403
(`weights-unguarded`); one started with it reads the bearer from that
environment variable before the model loads — an unset or empty variable
is refused (`weights-token-unset`) — and refuses with 401 a request whose
`Authorization: Bearer` header does not hold it (`weights-unauthorized`),
compared in time independent of where it differs and never echoed. A
`version` not above the served one is refused with 409
(`weights-version-stale`), so a trainer learns that another one pushed a
later policy to the same server.

## The engine

Every request is sampled through the generation engine
(src/runtime/infer/engine), which `ster tune grpo` samples its rollouts
through too. A request waits in line until one of the `--batch-rows` rows
and the blocks its longest continuation could need are free; a request
sent while others are sampling joins them at the next step, and the next
in line takes a row the moment one ends. Rows standing at one position
share one forward pass; a row admitted later steps on its own until it
reaches the others' position and then joins them. Rows are never padded,
because a padded row runs its tokens at shifted positions, which is
another sequence.

Keys and values live in a pool of `--kv-blocks` blocks of
`--kv-block-tokens` token slots, the whole pool made at the first request.
Requests with the same prompt token for token share its prompt pass and
its blocks; a row copies the prompt's last block only when it writes into
it while others still read it. A prompt's whole blocks are kept after its
last row ends, while the pool has room for them, and a later request whose
prompt begins with the same tokens under the same steering reads them
instead of computing them again (prefix caching): only its remaining
tokens are passed through the model. The kept blocks count as free, and
the least recently used prompt gives its blocks back when a row needs them.
A prompt with images, or a model whose cache holds anything beside keys
and values (a recurrent or state-space layer), shares only within one
request. A row is admitted only with every block its
longest continuation could need promised, so a running row never waits for
a block; a request whose prompt and `max_tokens` span more blocks than the
whole pool holds is refused (`ster.runtime.engine.request-unfit`) instead
of waiting forever.

Each choice is the continuation a single `ster generate` draws for its
prompt and seed: the same prompt pass, positions and keys, and its own
sampler. The only difference is below the model: a product over several
rows may round its last bit differently from one over a single row, so a
token can differ only when a draw lands within that rounding of a boundary
between two tokens.
