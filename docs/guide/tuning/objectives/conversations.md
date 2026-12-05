# Conversations

Part of [Training objectives](README.md): how [policy optimization](policy.md)
and `ster converse` play conversations of several turns, with a simulated user
or an environment writing the user's turns.

`--turns N` is required. Above one it samples whole conversations instead of single
completions. The prompt is the user's first turn; the policy answers it, and
`--user-model` writes the user's next turn by answering the same conversation
with every role swapped, at the run's own `--max-new-tokens`, `--temperature`
and `--top-p`. That repeats until the policy has written `N` turns or the
simulated user replies with nothing, which ends the conversation early. Both
models must render conversations through a chat template; a policy whose
template is absent or turned off is refused with `a conversation of several
turns needs the model's chat template, and this run's chat template is absent`,
and a user model without one with `the simulated user <MODEL> publishes no chat
template, so it cannot write a user's turn in a conversation`.

Each assistant turn is scored by `--reward` with the conversation before it in
front, and a conversation's reward is the sum over its assistant turns. A
conversation the simulated user ends early has fewer turns to earn from, so the
conversation's length in turns is part of the reward without a separate weight.
The advantage is the conversation's, centred on its group, and every assistant
turn in it carries that advantage; the loss averages each turn over its own
tokens and then over the conversation's turns. A refusal is whatever the reward
model scores low, never a list of phrases.

An explicit `--turns 1` with `--user-model` is refused with `a simulated user
writes turns between assistant turns, so it needs turns above one; this run
asked for one`, and `--turns` above one with neither a user model nor an
environment with `a conversation of <N> assistant turns needs a simulated user
model or an environment to write the turns in between`. A turn whose
conversation plus `--max-new-tokens` would pass `--max-sequence` is refused
with the turn number and both token counts rather than cut.

## An environment

`--environment <URL>` replaces both `--reward` and `--user-model` (giving it
beside `--user-model` is refused with `an environment writes the user's turns
itself`). After every assistant turn, the last included, Ster posts
`{"messages": [[role, text], ...]}` — the conversation so far, the prompt
first — with `STER_REWARD_BEARER` as the bearer when set, and reads
`{"observation": text or null, "done": bool, "reward": number}`. The reward is
the turn's; a conversation's reward is their sum, as with a simulated user.
`done: true` or `--turns` ends the conversation, and otherwise the observation
is the next user turn. A missing or non-numeric reward (`a reward that is
missing is not zero`), a `done` that is not a boolean, an observation that is
neither text nor null, and `done: false` with no observation are refused by
name, as are HTTP failures, with the environment's answer. The report names
the reward `environment:<URL>` and the checkpoint fingerprint the address.

## `ster converse`

`ster converse` plays the same conversations with no gradient, for
evaluation: `--model` (with an optional `--adapter`) answers, `--user-model`
or `--environment` plays the user, and each prompt in `--prompts` opens one
conversation of at most `--turns` assistant turns. Every conversation is
written to `--output` as one JSONL line, `{"prompt_index", "messages":
[{role, content}, ...]}` plus `"rewards"`, the environment's per turn, when
one played. `--max-new-tokens`, `--max-sequence`, `--temperature` and
`--seed` have no default: they decide what the evaluation measured. With a
simulated user, `--turns` below two is refused with `a conversation with a
simulated user needs --turns of at least 2; one turn is ster generate`.
