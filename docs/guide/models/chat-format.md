# The Wisent conversation format

Wisent's own models talk in one format. Zrodlo writes it into the model
(`tokenizer train --preset wisent-chat`, `model init`), and Ster renders it
for every trainer and for `ster serve`, then parses sampled turns back. This
page is the contract between the two. Every token, byte and key below is
required exactly as written.

## What it mirrors

The format is open and copied, not invented:

| Part | Mirrors | Source |
|---|---|---|
| Turns: `<|im_start|>`, role, newline, content, `<|im_end|>`, newline | ChatML, as Qwen2.5 writes it | [Qwen2.5-7B-Instruct `tokenizer_config.json`](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/main/tokenizer_config.json), [ChatML](https://github.com/openai/openai-python/blob/v0.28.0/chatml.md) |
| Tool declarations in the system turn inside `<tools></tools>`, calls as `<tool_call>` JSON `{"name", "arguments"}` `</tool_call>`, results in a `tool` turn | Hermes function calling, as Qwen2.5's template renders it | [NousResearch Hermes-Function-Calling](https://github.com/NousResearch/Hermes-Function-Calling), the Qwen2.5 template above |
| Reasoning between `<think>` and `</think>` at the start of the assistant turn, the markers added tokens that are not special | DeepSeek-R1's training template and Qwen3 | [Qwen3-8B `tokenizer_config.json`](https://huggingface.co/Qwen/Qwen3-8B/blob/main/tokenizer_config.json), [DeepSeek-R1, arXiv:2501.12948](https://arxiv.org/abs/2501.12948) |
| Messages as `role`, `content`, `reasoning_content`, `tool_calls` | OpenAI chat completions and Transformers' `apply_chat_template` | [Transformers chat templating](https://huggingface.co/docs/transformers/en/chat_templating) |

The format differs from ChatML in one way. The role is a special token
(`<|user|>`), not the word `user`. That way no text can spell a role.

## Tokens

`zrodlo tokenizer train --preset wisent-chat` adds these tokens ahead of
any `--special-token`. Each one is a single id that the trainer never
merges.

| Token | Kind | Meaning |
|---|---|---|
| `<|endoftext|>` | special | End of a text. It separates documents in pretraining and is the padding token. |
| `<|im_start|>` | special | Opens a turn. |
| `<|im_end|>` | special | Closes a turn. Generation stops on it. |
| `<|system|>`, `<|user|>`, `<|assistant|>`, `<|tool|>` | special | The turn's role, right after `<|im_start|>`. |
| `<image>` | special | The image placeholder: the token a vision-language model's `image_token_id` names ([vision.md](vision.md)). The template never writes it. Ster places `N` copies of its id before the sequence itself. |
| `<think>`, `</think>` | added, not special | Open and close an assistant turn's reasoning. |
| `<tool_call>`, `</tool_call>` | added, not special | Open and close one tool call. |

The reasoning and tool-call markers are not special, so a completion
decoded without special tokens still spells them for the parser below,
just as Qwen3 marks them. `model init` with such a tokenizer writes
`tokenizer_config.json` with this page's template as `chat_template`,
`<|im_end|>` as `eos_token`, `<|endoftext|>` as `pad_token` and no
`bos_token`. It also writes `[id(<|im_end|>), id(<|endoftext|>)]` as
`config.json`'s `eos_token_id` unless the configuration already states one.
Every checkpoint after it keeps both.

## Layout

A turn is `<|im_start|>` + role token + `\n` + content + `<|im_end|>` + `\n`.
The generation prompt is `<|im_start|><|assistant|>\n`. No BOS is written.

- **System.** It opens the conversation or is absent. A system turn
  anywhere else is refused by the template.
- **Tools.** When a render is given `tools` (OpenAI's list of
  `{"type": "function", "function": {name, description, parameters}}`),
  the system turn holds the system text, a blank line, and the tool block
  below. The block is written even without a system text.
- **Assistant.** The turn holds these parts in order:
  1. `<think>\n` + reasoning + `\n</think>\n\n`, when the message has
     `reasoning_content`.
  2. The content, when it is non-empty.
  3. Each call as `<tool_call>\n{"name": <name>, "arguments": <arguments>}\n</tool_call>`.
     A newline goes before a call that follows content or another call.
- **Tool.** A tool's result is its own turn,
  `<|im_start|><|tool|>\n{result}<|im_end|>\n`, in the order of the calls.

JSON in the template goes through `tojson`. Ster's `tojson` is
Transformers' `json.dumps(ensure_ascii=False)`, with `", "` and `": "`
between members and nothing escaped for HTML. A call's `arguments` may be
an object or a JSON string. A string is written as given.

## The template

This is `docs/examples/wisent-chat/chat_template.jinja`, and Zrodlo's
`<zrodlo>/src/tokenizer/chat/wisent.jinja` holds the same bytes. It uses only what
Ster's renderer supports. That renderer is minijinja (Jinja2's syntax,
filters and tests) plus what Transformers adds: `raise_exception`,
`strftime_now`, Python's string and mapping methods, and `tojson` as above.
Every line opens with whitespace control, and the last tag strips the file's
trailing newline, so the template writes nothing besides its strings.

```jinja
{#- The Wisent conversation format: docs/guide/models/chat-format.md. -#}
{%- set opens_with_system = messages | length > 0 and messages[0].role == 'system' %}
{%- if tools %}
{{- '<|im_start|><|system|>\n' }}
{%- if opens_with_system %}
{{- messages[0].content ~ '\n\n' }}
{%- endif %}
{{- '# Tools\n\nYou may call one or more functions. Their declarations, one JSON object per line:\n<tools>' }}
{%- for tool in tools %}
{{- '\n' ~ (tool | tojson) }}
{%- endfor %}
{{- '\n</tools>\n\nTo call a function, write its name and arguments as one JSON object between the call markers:\n<tool_call>\n{"name": <function-name>, "arguments": <arguments-object>}\n</tool_call><|im_end|>\n' }}
{%- elif opens_with_system %}
{{- '<|im_start|><|system|>\n' ~ messages[0].content ~ '<|im_end|>\n' }}
{%- endif %}
{%- for message in messages %}
{%- if message.role == 'system' %}
{%- if not loop.first %}
{{- raise_exception('a system turn may only open the conversation') }}
{%- endif %}
{%- elif message.role == 'user' or message.role == 'tool' %}
{{- '<|im_start|><|' ~ message.role ~ '|>\n' ~ message.content ~ '<|im_end|>\n' }}
{%- elif message.role == 'assistant' %}
{{- '<|im_start|><|assistant|>\n' }}
{%- if message.reasoning_content is string %}
{{- '<think>\n' ~ message.reasoning_content ~ '\n</think>\n\n' }}
{%- endif %}
{%- set said = message.content is string and message.content | length > 0 %}
{%- if said %}
{{- message.content }}
{%- endif %}
{%- if message.tool_calls %}
{%- for call in message.tool_calls %}
{%- set function = call.function if call.function is defined else call %}
{%- if said or not loop.first %}
{{- '\n' }}
{%- endif %}
{{- '<tool_call>\n{"name": ' ~ (function.name | tojson) ~ ', "arguments": ' }}
{%- if function.arguments is string %}
{{- function.arguments }}
{%- else %}
{{- function.arguments | tojson }}
{%- endif %}
{{- '}\n</tool_call>' }}
{%- endfor %}
{%- endif %}
{{- '<|im_end|>\n' }}
{%- else %}
{{- raise_exception('the Wisent chat format has no role ' ~ message.role) }}
{%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
{{- '<|im_start|><|assistant|>\n' }}
{%- endif -%}
```

## Reading a turn back

`ster::chat::parse_completion(text) -> Parsed` reads a sampled assistant
turn. Its source is `src/chat/format/parse.rs`. The text may be decoded
with or without special tokens, and it ends at the first `<|im_end|>` or
`<|endoftext|>`.

- **`reasoning`** is the text between a leading `<think>` and the first
  `</think>`, trimmed. A turn cut off before `</think>` is reasoning to its
  end. A turn that does not open with `<think>` has none.
- **`tool_calls`**: each `<tool_call>` … `</tool_call>` block whose body is
  one JSON object of exactly a non-empty text `name` and an object
  `arguments` becomes a `ToolCall { name, arguments }`.
- **`content`** is everything else, trimmed. A block that is no call stays
  in the content as the model wrote it, and a `Fault { call, kind, reason,
  text }` names it. The kinds are:
  - `tool-call-unclosed`: no `</tool_call>` follows the block;
  - `tool-call-not-json`: the body is not JSON;
  - `tool-call-not-a-call`: the body is not one object of `name` and
    `arguments`.

`ToolCall::to_openai(id)` writes OpenAI's
`{"id", "type": "function", "function": {"name", "arguments": "<JSON>"}}`.
`ToolCall::from_openai` reads that shape, or the flat `{"name",
"arguments"}`. `partial(text)` is the settled reasoning and content of a
turn still being sampled. Each is the start of what the parse of the
finished turn reads, which is what a stream sends.

An assistant message whose text carries this markup is rendered as its
parts wherever Ster renders a `Message`. This covers a DPO or reward pair
side, a GRPO turn rendered back into its context, and a `ster serve` turn
sent as text. With this template the parts render to the same bytes the
model wrote.

## Training on it

- **SFT examples.** `ster tune sft --examples` reads a conversation as an
  example. The conversation can be a row of OpenAI's `messages` (and
  `tools`) in JSON Lines or a JSON list, or an entry with `messages` in
  `{"examples": [...]}`. Its roles are `system` (first only), `user`,
  `assistant` and `tool`. An assistant message may carry
  `reasoning_content` and `tool_calls`. A row of an optional system turn,
  one user turn and one plain assistant turn is still one prompt and its
  completion.
- **Targets.** Every assistant turn is a target, its `<|im_end|>\n`
  included. A turn starts where the render of the turns before it, with
  the generation prompt, ends. Everything else is context: system, tools,
  user, tool turns, and the markers that open the assistant turn. Each
  piece is tokenized alone. A template that renders an earlier turn
  differently once later turns follow it is refused.
- **`--reasoning-loss keep|mask`** (default `keep`). `mask` makes the
  reasoning text context rather than target, and keeps `<think>` and
  `</think>` as targets. A run that masks records `reasoning_loss` in its
  `--resume` fingerprint. `ster tune evaluate` scores a conversation's
  target tokens.
- **DPO and reward.** A pair side in this markup is rendered as an
  assistant turn with its reasoning and calls.
- **GRPO.** Each later turn is sampled from the whole conversation
  rendered with its parts. An environment's observation after a turn that
  made a tool call is a `tool` turn in the policy's context.

## What a judge reads

Nothing that leaves Ster to be judged carries a thought. This covers an
environment (`--environment`, Poligon's `/turn`), a `--reward` HTTP scorer,
a reward model artifact, and the simulated user. Each of them reads an
assistant turn as `ster::chat::judged`: its final content alone, the
reasoning removed by the parser, then each tool call on a line of its own
as `{"name": …, "arguments": …}`. A turn cut off mid-thought reads as
empty text. A turn without reasoning or a call is posted as written.

Poligon reads the last `ANSWER:` line or fenced block of that text, so an
`ANSWER:` inside the reasoning is never paid. The posted conversation
keeps the prompt first and the roles `user` and `assistant`. A tool's
result goes as the user's turn, and no system turn is ever posted. `ster
converse` shows the same transcript.

## Serving it

`ster serve` renders `tools`, earlier `tool_calls`, `reasoning_content` and
`tool` messages through the template. It answers each chat choice through
the parser, with `reasoning_content`, `tool_calls` and `finish_reason`
`tool_calls` ([serve.md](../start/serve.md)).

## Refusals

- A system turn after the first, or a role outside the four
  (`ster.chat.template.render-refused`, raised by the template).
- An earlier assistant turn rendered differently once later turns follow
  it (`ster.chat.template.turns-unstable`).
- A turn whose start cannot be found (`ster.chat.template.boundary-absent`).
- An unknown `--reasoning-loss` (`ster.chat.template.reasoning-loss-unknown`).
- A conversation with no assistant turn, a late system turn, or a turn the
  format cannot read (`ster.tune.examples.example-conversation-unfit`).
- A conversation on a run without an applied template
  (`ster.runtime.encode.conversation-untemplated`).
- `tools` for a model whose template reads none, or on a text completion
  (`ster.serve.field-unsupported`).

## Tests

- `tests/chat/template.sh`: the refusals through the binary.
- Zrodlo's `<zrodlo>/tests/pretraining/tokenizer/chat.rs`: every token is one id,
  and `model init` writes the template.
