# Training objectives

Supervision, preference optimization, steering-direction preference training,
reward modelling, policy optimization and labelled decision training.
[Fine-tuning](../fine-tuning.md) covers their shared input contract. This page
holds supervised fine-tuning, preference optimization (DPO and IPO), BiPO and
labelled decision training; the rest have pages of their own:

- [Reward modeling](reward.md): `ster tune reward`, the scalar judge policy
  optimization scores with.
- [Policy optimization](policy.md): `ster tune grpo`, learning from text the
  policy writes.
- [Conversations](conversations.md): policy optimization and `ster converse`
  over several turns, with a simulated user or an environment.

## Supervised fine-tuning

`--examples` reads `{"examples": [{"prompt": "…", "completion": "…"}]}`, with an
optional `name`. An example may also carry `"system": "…"`, the system turn the model
will be served with: the chat template renders it before the user turn, it belongs to
the prompt side and is never a target, and it is what lets a model that is served
under an instruction be trained under that same instruction. A blank `system` is
refused with `example set <label> contains an empty system prompt`, and an example with
a `system` on a run whose chat template is `absent` or `off` is refused with
`training example has a system prompt, which only a chat template can place, and this
run's chat template is <absent|off>`, because raw text has no place for a system turn.
`ster tune evaluate` reads the same field and echoes it in each scored entry.
On a vision-language checkpoint an example may also carry `"images": ["a.png", …]`.
Paths are relative to the example file. The images are read before the prompt, and
their image tokens count toward `--max-sequence`. The adapters train on the image
features. `--train-vision projector|tower` also trains adapters on the projector, or on
the projector and the tower. The legacy `prompt`/`completion` rows
carry `images` the same way. `ster tune evaluate` refuses an example with images. See
[image input](../../models/vision.md).
Examples written in the reference fixture's vocabulary are checked in as
[`docs/examples/tuning/examples.json`](../../../examples/tuning/examples.json).
A set other trainers publish is read too, as a JSON list or JSON Lines of rows, each
row's form read from its fields: OpenAI's fine-tuning `messages` (`role`, `content`)
and its legacy `prompt` and `completion`, ShareGPT's `conversations` (`from`:
`system`, `human`, `gpt`; `value`) and Alpaca's `instruction`, optional `input` and
`output`, whose prompt is the instruction followed, after a blank line, by a
non-empty input. A conversation is one example when it is an optional system turn,
one user turn and one assistant turn; one of more turns is refused with
`row <n> of example set <label> is a conversation of other turns than one example's`,
and a row of none of these forms with `... is none of the forms an example row is
read in`, naming its fields.
An offline checkpoint is created with
`ster model fixture create --from docs/examples/model/fixture.json --output <DIR>`.
That declaration selects the grouped-query Llama architecture, native
vocabulary and seeded initialization explicitly; the command supplies no
numerical preset. See [Native model fixtures](../../models/fixtures.md).
An example longer than `--max-sequence` tokens is skipped because a cut
completion would teach the model to stop early.

The objective is next-token cross-entropy over the completion tokens only. For a
joined sequence of `n` tokens whose completion begins at `boundary`, the scored
logits are `narrow(1, boundary - 1, n - boundary)` against the targets
`ids[boundary..]`: the distribution that predicts a token sits one position to
its left, and the prompt is never a target, because an operator writing a prompt
and a completion is not asking the model to learn to reproduce the prompt.

The report records
`examples`, `trained_examples`, `skipped_long`, `epochs`, `steps`,
`trainable_tensors`, `trainable_parameters`, `first_loss`, `final_loss`,
`mean_final_epoch_loss`, `rank`, `alpha`, `targets`, `layers`,
`learning_rate`, `accumulation`, `batch`, `chat_template`, and `precision`.

A learning rate that is not a finite number above zero is refused before the
first forward pass with
`supervised fine-tuning requires a finite learning rate above zero`, and a set
in which nothing fits the limit with
`every example is longer than the sequence limit, so there is nothing to train on`.

`--pack <N>` lays each forward's examples end to end in rows of at most `N`
tokens (at least `--max-sequence`) instead of one example a padded row; a
mask keeps every example attending within itself, so under relative
positions (rotary, ALiBi) each reads what it reads alone and the run trains
as an unpacked one does, with less padding computed. A model whose position
table, chunked attention or recurrent mixers count from the row's start, or
one under tiled attention, refuses it, as do examples with images.

Every trainer takes AdamW's `--weight-decay`, `--adam-beta1`,
`--adam-beta2` and `--adam-epsilon`, Candle's and PyTorch's defaults (0.01,
0.9, 0.999, 1e-8) when left out, and records them as the report's
`optimizer`. `tune sft`, `distill` and `dpo` score a held-out set
(`--eval-examples`, or `--eval-pairs` for DPO) every `--eval-every` steps
and after the last, as `tune evaluate` scores it, reporting each score
under `validation`; `--keep best` writes the weights of the lowest-scoring
step rather than the last.

## Representation finetuning

`ster tune reft` learns a low-rank edit of one layer's states (DiReFT, Wu
et al., arXiv 2404.03592): every state `h` at `--layer` becomes
`h + upᵀ (down · h + bias)`, `down` and `up` `--rank` rows of the model's
width, trained by AdamW at `--learning-rate` for `--epochs` so the frozen
model writes each example's completion, the loss SFT's. `up` starts at zero,
so the first step is the model's own; the model's weights are never
touched. It writes an intervention file (`method: "direft"`, the layer,
rank and the three tensors as numbers) that `ster generate --intervention`
applies beside any steering, refused on another model or width.

## Distilling steering into adapters

`ster tune distill` trains adapters that make the unsteered model answer as
the steered one does, so a behaviour found with a steering vector ships as
an adapter any PEFT consumer loads. It takes every flag of `ster tune sft`,
the steering flags of `ster generate` (`--vector` with its `--strength`,
repeated, per layer if asked, and `--ablate`, `--ablate-everywhere`), the
teacher's `--max-new-tokens`, `--temperature` and `--top-p`, and
`--distilled`, the file the teacher's answers are written to.

The teacher is the base model steered on every pass. It answers each
example's prompt from `--examples`, under its `system` turn when it has one
and through the chat template the student trains with, at `--seed`, exactly
as `ster generate --prompts` would answer it under the same steering. Its
answers replace the examples' completions in a set of the same shape
written to `--distilled`, and the teacher is dropped before the student is
loaded. The adapters are then trained on that set as `ster tune sft` trains
any set: sequence-level distillation (Kim and Rush, arXiv 1606.07947),
which learns the steered model's answers rather than its per-token
distribution, keeps the run one supervised fine-tune with all its settings,
checkpoints and refusals, and leaves the training data on disk to be read
before it is trusted. The sidecar's `train.distill` records `examples`,
`distilled`, `vectors`, `strengths`, `ablated`, `max_new_tokens`,
`temperature` and `top_p`, beside every field of the SFT report.

A run without a `--vector` is refused, since its teacher would be the
student; so is a `--distilled` that names `--examples`, which would lose the
source's completions, and an example that is a conversation or reads
images, which the teacher cannot be asked. A teacher that ends an answer
before its first token is refused rather than trained toward an empty
completion.

## Preference optimization

`ster tune dpo` trains the same adapters against a preference instead of a
target. It takes `--pairs`, the contrastive pair set `ster vector train` already
reads: the positive side is the chosen response and the negative side the
rejected one, so a set written for steering trains a preference without being
rewritten and [`docs/examples/pairs.json`](../../../examples/pairs.json) runs
offline on the declared reference fixture.

The objective needs the frozen reference model's log-probabilities of the same
two sequences. Ster gets them from the model it already has, by skipping the
low-rank update at every projection for that pass. That is exact rather than
approximate: `B` is zeros before the first step, so the base weights *are* the
model the policy started as, and a second copy of the checkpoint would double
the resident set to compute numbers these weights already hold. It is also why
the first step's loss is exactly `ln 2` — an identity adapter has a log-ratio
of zero — which is the cheapest available check that the two passes agree. The
reference is scored once for the whole run rather than once per epoch, because
a frozen model's log-probability of a fixed sequence is a constant.

A pair may state the text both sides answer as `{"prompt", "positive",
"negative"}`. Then each side is rendered as that prompt's user turn answered
by the side (prompt then side, without a chat template), and only the
answer's tokens are scored, as TRL scores completions. A pair without one is
two complete texts scored whole: when they share a leading prefix — exactly
what `ster pairs synthesize` writes as `Question: …\nAnswer: …` — the prefix
sits at the same positions on both sides and cancels out of DPO's value and
gradient.

`--loss` selects the objective. `dpo` is the sigmoid loss the DPO paper
derives, `-log σ(β·margin)`, evaluated through the softplus form that does not
overflow once the policy is confident. `ipo` is the same machinery with the
squared error of equation 17, `(margin - 1/(2β))²`, over log-probabilities
divided by the number of answer tokens: IPO's target is a fixed number, and a
target a long sequence reaches by length alone is not a preference signal.
An average does not cancel a shared question, so `ipo` needs every pair's
`prompt` and refuses a pair without one with `ipo divides each side's
log-probability by the number of completion tokens, and pair <N> states no
prompt` (BiPO's `--loss ipo` too).

Three more losses read the same pairs through the same passes:

- `kto` (Ethayarajh et al., arXiv 2402.01306) scores each side on its own
  against a reference point `z`: `λ_D·(1 − σ(β(r_w − z))) + λ_U·(1 − σ(β(z −
  r_l)))`, `r` each side's log-ratio against the reference and `z` the pair's
  mean log-ratio clamped at zero and held constant (the pair's own estimate
  of the KL term KTO takes from its batch). `--desirable-weight` and
  `--undesirable-weight`, `λ_D` and `λ_U`, are required and above zero. At the
  first step the policy is the reference, so a pair's loss is `(λ_D + λ_U) / 2`.
- `orpo` (Hong et al., arXiv 2403.07691) reads no reference: the chosen
  side's mean negative log-likelihood plus `--lambda` times `−log σ` of the
  log odds ratio, the odds of each side's mean per-token probability `p`
  being `p / (1 − p)`. At `--lambda 0` it is `ster tune sft` on the chosen
  side.
- `simpo` (Meng et al., arXiv 2405.14734) reads no reference:
  `−log σ(β·(mean log π(y_w) − mean log π(y_l)) − γ)`, `--gamma` the margin
  the chosen side must win by.

`orpo` and `simpo` average over answer tokens as `ipo` does, so they need
every pair's `prompt`; a run of either scores no reference. A loss's own
setting left out is refused with `the <loss> loss needs --<flag>`, one out of
range with `--<flag> <value> is not <bound>`, and one another loss reads with
`--<flag> is read only by the <loss> loss`, all before any weight is read.
BiPO takes only `dpo` and `ipo`. Anything else is refused with
`unknown preference loss "rso"; expected dpo, ipo, kto, orpo or simpo`, and a
non-positive `--beta` with `direct preference optimization requires a finite
beta above zero`. A pair with a side over `--max-sequence` is skipped whole,
because half a pair states no preference, and a set in which nothing fits is
refused with `every pair is longer than the sequence limit, so there is
nothing to train on`.

The report records `loss`, `beta`, `gamma`, `lambda`, `desirable_weight`,
`undesirable_weight` (each `null` unless the loss reads it), `pairs`,
`trained_pairs`, `skipped_long`, `epochs`, `steps`, `trainable_tensors`,
`trainable_parameters`, `first_loss`, `final_loss`, `mean_final_epoch_loss`,
`accuracy`, `mean_reward_margin`, `mean_chosen_reward`,
`mean_rejected_reward`, `rank`, `alpha`, `targets`, `layers`,
`learning_rate`, `accumulation`, `batch`, `chat_template`, and `precision`.
The implicit reward is
`β·(log π - log π_ref)`, `accuracy` is the share of pairs whose chosen side
already earns the larger one, and both are measured over the final epoch, so
they describe the adapter that was written rather than an average over a policy
that was still moving.

## Steering-vector preference optimization (BiPO)

`ster tune bipo` learns one steering vector instead of an adapter, by the
bi-directional preference optimization of Cao et al. (arXiv 2406.00045), with
the pairs, loss and reference of `ster tune dpo`. Its settings, refusals,
report and checkpoints are in [BiPO](../../steering/methods/bipo.md).

## Labelled decision training

`ster tune decide` learns the probability of a labelled answer, not a generated
completion. Its `--examples` uses the labelled decision examples read by
[calibration](../../decisions/calibration.md). Each labelled question expands into
the cyclic answer orders the explicit `--permutations` requests. The batch
counts those expanded rows, not whole example documents.

The output is a generation adapter. Its report distinguishes `examples`,
`questions`, `rows`, `trained_rows` and `skipped_long`, and records the
permutation setting, losses, epochs, steps and LoRA parameters. The native
`tune/decide` operation takes the same inputs, including required
`permutations` and `warmupSteps`; Ster Desktop's Decision adapter objective
shows those fields and reports actual question and row counts.
