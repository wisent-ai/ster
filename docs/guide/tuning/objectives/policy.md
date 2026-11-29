# Policy optimization

Part of [Training objectives](README.md). Conversations of several turns, with
a simulated user or an environment, are on [Conversations](conversations.md);
the reward artifact a run may score with is on [Reward modeling](reward.md).

`ster tune grpo` is the only trainer that learns from text the model writes
rather than text someone wrote for it. `--prompts` reads
`{"prompts": ["…"]}`, the shape `ster extract` already takes; six prompts in
the reference fixture's vocabulary are checked in as
[`docs/examples/tuning/grpo-prompts.json`](../../../examples/tuning/grpo-prompts.json). For each
prompt it samples `--group` completions, scores them, subtracts the group's own
mean, and steps the policy toward the ones that beat it.

The group *is* the baseline. Classic policy gradient needs a second network to
say whether a reward was good; sampling several completions for one prompt and
using their mean removes that network entirely and makes the advantage
scale-free. What it costs is `--group` generations per prompt, which is the
dominant cost of the loop. Two is the smallest group that means anything, and a
smaller one is refused with
`group-relative policy optimization requires a group of at least two completions, because the group is the baseline`.
`--temperature` must exceed zero for the same reason `pairs synthesize`
requires it: argmax would draw one identical completion per group.

`--reward` names where a completion's score comes from, and the three sources
exist for different reasons. `length`, the default, counts the tokens the
policy emitted — a deterministic function with no model behind it, which is
what makes the loop runnable and checkable with no judge, no artifact and no
download. If reward does not rise under it, the bug is in the loop. An
`http://` or `https://` address is an outside scorer, for a quality Ster holds
no model of (an AI-text detector, a house judge, a game environment that pays
a move): every completion is posted as `{"prompt": "<prompt>", "text": "<completion>"}`,
the prompt being the group's original input for a single-turn run, or a JSON
array of `[role, text]` pairs containing every turn before this completion for a
simulated-user run. The scorer is sent text alone: a prompt's images are
never posted, so a scorer judging answers about images judges them blind.
`STER_REWARD_BEARER` supplies the bearer when set.
An absent bearer permits an unauthenticated scorer; a present blank or
non-Unicode value refuses by name before any scorer request rather than
silently dropping authentication. The reward is the number at the JSON
pointer the address's fragment names —
`--reward 'https://detector.example/score#/ai_probability'`; the
fragment is not sent. An address without a fragment is refused with
`reward scorer "…" names no field`. HTTP refusals preserve the status and body;
an unreadable refusal names the scorer, status and underlying read error.
Malformed JSON or a missing reward field retains the whole answer: a missing reward is not zero. Anything else is a
path to a reward artifact from `ster tune reward`, loaded frozen beside the
policy, its head kept in the f32 it was trained in. It renders each
completion as its pairs were rendered — through the chat template when its
report says `applied`, as raw text otherwise; as the answer to the prompt (or
the closed conversation) when `pair_prompts` is true, as the answer alone when
it is false — so it never reads a rendering it was not fitted in. Its report
also records `pair_images`, whether any pair it trained on showed images.
When it is true, the artifact encodes each prompt's images once per step
through its own tower (and its vision adapters, if it trained any) and
scores every completion of that prompt with those image tokens in front,
as its pairs were read; a prompt without images is scored as text. When it
is false and a prompt shows images, the run is refused before anything is
sampled (`ster.tune.reward.images-unshown`, `prompt 1 shows 2 image(s),
and the reward artifact was trained on pairs without images`). The length
reward counts tokens whatever the prompt shows. An
artifact whose report records none of these is refused with `the artifact's
training report does not record …`, and one trained through a template its
model no longer resolves with `the model now resolves no template`. A
generation adapter passed there is refused with
`adapter artifact is a generation adapter, not a reward model`, and a path that
is neither with
`reward source "nope" is neither the keyword length nor a file that exists`.
The reward source is resolved before the policy is loaded, so a mismatch is
refused before an operator waits out a policy load to hear it.
Conversation reward sums and group mean/variance must remain finite. An
overflowing sum or non-finite normalization reports the observed values and
refuses that group before a policy update; it is not treated as a tied group
with zero advantage. An empty sampled group is refused before normalization.

Each prompt is measured for `--max-sequence` exactly as it is sampled, inside
the chat template's markers when one is applied, and the prompts are shuffled
every iteration from `--seed`, so a resumed run takes the same order.

## Sampling in batches

`--rollout-batch N`, `--kv-block-tokens T` and `--kv-blocks B` are
required. Every prompt of an optimizer step (`--accumulation` of them) has
its `--group` conversations played together, a turn at a time, through the
generation engine `ster serve` also runs ([Serving a
model](../../start/serve.md#the-engine)): at most `N` rows share a forward
pass, and their keys and values live in a pool of `B` blocks of `T` token
slots. `--rollout-batch 0` is refused with `group-relative policy
optimization samples at least one completion per forward pass`, and a pool
of no block or no slot with `ster.runtime.engine.pool-empty`.
`--rollout-batch 1` samples one completion at a time; `--group` times
`--accumulation` puts a whole step in one batch.

A completion takes a row the moment one is free: the next in line is
admitted as soon as a row ends, not when the rest of its batch does, and
only once the pool can promise every block its longest continuation could
need, so a running row never waits for a block. A completion whose prompt
and `--max-new-tokens` span more blocks than the whole pool holds is
refused (`request-unfit`). The completions of one prompt share its prompt
pass and its blocks, a row copying the prompt's last block only when it
writes into it while others still read it. After that each pass reads the
token every row last sampled, at the position the rows stand at; rows from
prompts of different lengths stand at different positions, so the rows
furthest behind step first and join the others the moment they reach their
position. Rows are never padded: a left-padded row runs every real token at
a shifted position — another rotation, another learned position, another
sliding window — which is a different sequence from the one an unbatched
sample runs.

So each row is the unbatched sample of its own request: the same prompt
pass, the same positions and keys, its own sampler seeded as before, the
same stopping rule, and the same tokens for the same seed. The one
difference is below the model: a matrix product over several rows may
round its last bit differently from the same product over one, so a row's
logits agree with the unbatched ones to rounding, and a draw lands on
another token only when its uniform falls within that rounding of a
boundary between two tokens. `--rollout-batch` and the pool are therefore
not part of a checkpoint's fingerprint: a run may resume at another width.

Seeds are counted per conversation. Each conversation of a step takes a
block of the run's draw counter as long as its longest play — one draw per
assistant turn, and with `--user-model` one per reply between two of them;
conversation `c` of the step's `p`-th prompt starts at block
`p · --group + c`, and the counter moves past every block the step
reserved. A single-turn run reserves one draw per completion, which is
exactly the seed sequence it drew sampling one completion after another. A
conversation that ends early leaves the rest of its block unused, so later
conversations' seeds do not depend on how an earlier one played.

Multi-turn conversations batch the same way: every open conversation's
assistant turn is sampled in one batch, then every simulated user's reply
in another; an `--environment` is asked about each conversation in turn.
A reward artifact scores the step's assistant turns `--rollout-batch` to a
right-padded pass, each read at its own last token, which agrees with
scoring them one at a time to the same rounding; `length` and an outside
scorer score each completion as before. T5 checkpoints sample each row on
its own, because their decoder reads an encoder output the engine keeps no
row of. `ster converse` declares no pool: each of its conversations keeps
its sequence in one block.

## Decisions

Four details are decisions rather than defaults, though the last three are
what [the per-token objective](#the-per-token-objective) does when none of
its flags is given. Every token is scored where
it was drawn: the policy and the reference are scored on the logits divided
by `--temperature`, as the sampler divides them and as TRL scores its
completions, and `--top-p` must be 1 (`a nucleus below 1 draws from a
truncated distribution those log-probabilities do not describe`). The
advantage is `(r - mean) / std` over the group with the *sample* standard
deviation (`n - 1`), the estimator DeepSeekMath and TRL use. A group whose
completions all scored the same has advantages of exactly zero and
contributes only its KL term; there is no epsilon in the denominator — a floor
there would turn "no signal" into "amplify the rounding". With one gradient
step per sampling round the importance ratio `π_θ/π_old` is exactly one,
because `π_old` *is* `π_θ`, the very distribution the tokens came from; it is
written as `exp(logp - logp.detach())` anyway, which keeps the reported loss on
the published scale, `-A + β·KL`. The KL is the k3 estimator, `exp(d) - d - 1`
for `d = log π_ref - log π_θ` at the sampling temperature, non-negative for
every sample and unbiased for the divergence because the tokens are drawn from
`π_θ`; `π_ref` is the frozen base, reached by skipping the adapters.

Together those make the first step's loss exactly zero, this objective's
identity check: a fresh adapter is the reference, so every KL term is zero,
and the advantages are mean-centred, so the policy term is zero too.

The report records `reward`, `prompts`, `trained_prompts`, `skipped_long`,
`group`, `turns`, `user_model`, `environment`, `max_grad_norm`, `iterations`,
`steps`, `beta`,
`trainable_tensors`, `trainable_parameters`, `first_loss`, `final_loss`,
`mean_reward`, `mean_kl`, `policy_loss`, `max_new_tokens`, `temperature`,
`top_p`, `seed`, `rank`, `alpha`, `targets`, `layers`, `learning_rate`,
`accumulation`, `objective` (below), `chat_template`, `precision`, and
`history` — one entry per
iteration carrying `iteration`, `groups`, `completions`, `mean_reward`,
`reward_spread`, `mean_kl`, `policy_loss`, `mean_turns`,
`mean_completion_tokens` (per assistant turn) and `dropped_groups`. The
history is the point: a
single mean over a policy that moved the whole time hides exactly the trend the
run exists to show.

## The per-token objective

Every flag below is optional, and left out each is the loop above exactly:
one optimizer step per rollout batch, a ratio of exactly one, each turn
averaged over its tokens, the advantage divided by the group's sample
standard deviation, and the k3 KL. A token's objective is

```text
w · min(r·A, clip(r, 1 - low, 1 + high)·A) - β·k3
```

and the report's `objective` records every flag the run was given (`null`
for one left out). A checkpoint written with any of them resumes only a run
given the same; one written with none resumes as it always did.

**Several updates per rollout batch.** `--updates-per-batch K` passes over
each batch, each pass cut into `--mini-batches M` optimizer steps on a share
of its groups, `K·M` steps per batch. Before the first, the policy scores
every sampled turn once more with no gradient: that is `π_old`, the
trainer's view of the weights that sampled the batch, and every later step's
ratio is measured against it. Past the first step the ratio is no longer
one, so it is clipped — `--clip-low` and `--clip-high` are required, and
`--updates-per-batch 2` without them is refused (`updates-unclipped`). A
token whose ratio has passed the bound on the side its advantage pushes
keeps the bound's value and no gradient, PPO's `min` (arXiv:1707.06347);
an upper bound above the lower is DAPO's clip-higher (arXiv:2503.14476,
0.2 and 0.28 there), which lets a token the policy barely chose gain more
than one it already favours. `--mini-batches` above `--accumulation` is
refused (`mini-batches-exceed-groups`), and so is a `--checkpoint-every`
that is not a multiple of `K·M` (`checkpoint-mid-batch`): a checkpoint is
written between batches. The learning-rate schedule counts `K·M` steps per
batch.

**Loss aggregation.** `--aggregate sequence`, the default, averages each
turn over its tokens, the turns over their count and the conversations over
the group's. `--aggregate token` sums every kept token of a mini-batch and
divides by how many there are across every rank (DAPO's token-level loss),
so a long completion weighs by its length rather than as one vote.

**Advantage scaling.** `--advantage-scale std` divides by the sample
standard deviation; `--advantage-scale none` leaves the advantage at
`r - mean` (Dr. GRPO, arXiv:2503.20783), which removes the bias toward
groups whose completions barely disagree. A group whose rewards are all
equal has advantages of exactly zero under either.

**Sequence ratio.** `--ratio sequence` replaces each token's ratio by its
turn's length-normalised ratio `exp(mean(log π_θ - log π_old))`, clipped as
a whole by `--sequence-clip-low` and `--sequence-clip-high` (GSPO,
arXiv:2507.18071, 0.0003 and 0.0004 there): a single token's ratio
swings when a mixture-of-experts router sends it to other experts between
steps, and the turn's geometric mean does not. Each token carries the
sequence ratio's value with its own log-probability's gradient, so the
turn's mean differentiates to GSPO's `s·mean(∇ log π)`. A clip of the ratio
the run does not compute is refused (`clip-unused`).

**Dynamic sampling.** `--resample-uniform-groups` drops every group whose
rewards are all equal — its advantages are zero and it teaches only its KL —
and draws more prompts, from the rest of the iteration in its order, until
the step holds `--groups-per-step` groups whose rewards differ (DAPO). The
step draws `--accumulation` prompts first and then the shortfall, at most
`--max-extra-draws` beyond the first; a step that spends the cap first is
refused (`resample-cap-reached`) rather than stepping on fewer groups than
it declared, and an iteration that ran out of prompts without one such
group is refused (`groups-uniform`). The last step of an iteration that runs
out of prompts steps on what it found. Groups found beyond
`--groups-per-step` are left unused. The schedule counts the most steps
the run can take, one per `--accumulation` prompts. `dropped_groups` in the
history counts the groups dropped, and a checkpoint records how many
prompts of the iteration were drawn, so a resumed run draws the next one.

**Overlong shaping.** `--overlong-buffer L` lowers a turn's reward linearly
over the last `L` tokens before `--max-new-tokens`, to -1 at the budget
(DAPO's soft overlong punishment), before the group's baseline is taken;
`L` must lie between 1 and the budget (`overlong-buffer-unfit`).
`--mask-truncated` leaves every turn the budget cut off out of the loss: it
adds no token, and a conversation with no turn left counts in its group's
mean as zero. A mini-batch with no token left on any rank takes no step, and
an iteration with none at all is refused (`truncated-all`).

**Train/inference mismatch.** The engine records each token's
log-probability as it draws it, and the trainer scores the same token in
another kernel, so the two differ by rounding — or, with a rollout server,
by the weights it still serves. `--tis-cap C` weighs each token's policy
term by `min(π_old / π_sampler, C)`, a constant: truncated importance
sampling (Yao et al. 2025, "Your efficient RL framework secretly brings you
off-policy RL training"). With one step per batch `π_old` is the policy's
own value; `C` must be finite and above zero (`tis-cap-unusable`).

Every count a step's shape depends on — groups found, tokens kept — is
summed over the data-parallel ranks, so every rank takes the same steps
and refuses at the same point.
