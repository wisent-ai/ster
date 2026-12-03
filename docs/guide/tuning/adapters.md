# Working with a trained adapter

Folding one into the base weights, scoring a checkpoint with it, reading what
it declares, and the contract every artifact this product writes satisfies.

## Variants

Every adapter trainer (`ster tune sft`, `dpo`, `decide`, `grpo`, `reward`)
takes two variants beside `--rank` and `--alpha`, each off unless named:

- `--rank-stabilized` scales the update by `alpha / sqrt(rank)` rather than
  `alpha / rank` (rsLoRA, Kalajdzievski, arXiv 2312.03732). Dividing by the
  rank keeps a higher rank from raising the effective learning rate, and at
  a high rank it also starves the update of any; the square root does the
  first without the second.
- `--dora` trains weight-decomposed adapters (DoRA, Liu et al., arXiv
  2402.09353): beside each low-rank pair, a magnitude `m`, one length per
  output row, and the adapted weight `W + scale·B·A` has each row rescaled
  to its length. The output of a projection is `bias + (m / ‖W + scale·B·A‖)
  ⊙ (W·x + scale·B·A·x)`, the row lengths detached from the gradient as the
  paper and PEFT detach them. `m` starts at the base's own row lengths, so
  the first step is the base model's, as it is for a plain adapter; it is
  set on the first pass that reads it, because the base weights are mapped
  after the adapters are drawn, and a resumed run keeps the trained one.

Both are taken with `--train-vision` and neither with `--full`, which trains
no adapter. The sidecar records `rank_stabilized: true` and
`decomposed: true` only when they are on, so a plain adapter's sidecar reads
as it always did; a decomposed adapter's safetensors holds
`layers.<layer>.<target>.magnitude` (`<module>.magnitude` for the image path)
beside each pair, `[outputs]` long. A resume fingerprint states a variant
that is on, so a checkpoint resumes only into the variant that wrote it.
`ster tune inspect` prints the scale the variant gives and the two flags as
the sidecar does.

## Experts and state-space mixers

On a mixture of experts the feed-forward has no single gate, up or down
projection, so `--targets` there takes `expert_gate`, `expert_up` and
`expert_down` (`w1`, `w3`, `w2` in Mixtral's names): one adapter per layer
and kind, shared by every routed expert of the layer, applied to each
expert's projection as a dense adapter is applied to the dense one. The
shared expert, if any, keeps none; latent experts (Nemotron-H), which read a
narrower state, take none. On a Mamba model `state_in` and `state_out` adapt
each mixer's `in_proj` and `out_proj`; a Mamba-2 scan takes none, and asking
a Mamba model for an attention target is still refused. Neither kind has
one tensor to fold into, so `tune merge` and `tune export` refuse them, and
`--dora` refuses an expert target, whose magnitude would need one weight.

## A quantized base

`--precision q8` and `q4` hold every decoder projection weight as Ggml's
Q8_0 or Q4_0 blocks, a quarter or an eighth of its f32 bytes, and multiply
by their dequantization at each pass; activations, adapters and their
optimizer state stay f32 (QLoRA's split, Dettmers et al., arXiv
2305.14314). A weight whose rows are not whole blocks stays f32, and the
run says how many were held and kept. `--dora` and `--full` are refused at
these precisions: a decomposed adapter's magnitudes and a full run's
weights are the very weights the blocks approximate.

## Importing a PEFT adapter

`ster tune import --model <MODEL> --peft <DIR> --output <ADAPTER>` reads a
PEFT LoRA directory (`adapter_config.json` and `adapter_model.safetensors`)
trained on `<MODEL>` and writes a Ster adapter: every `lora_A`/`lora_B`
pair placed at the projection it names, rsLoRA and DoRA carried over. A
bias, `fan_in_fan_out`, `modules_to_save`, another PEFT type, a tensor no
projection of the model takes, or layers that do not all hold the same
targets are refused (`ster.tune.import`).

## Merging

`ster tune merge` folds an adapter into the base weights and writes an ordinary
checkpoint directory: `model.safetensors` beside the source's own `config.json`
and `tokenizer.json`, which is exactly what `--model` accepts. An adapter is the
right shape while it is being trained and while it is one of several a caller
might swap between, and the wrong shape once it is finished and permanent — it
costs two extra matmuls per adapted projection per token forever, and it means
the model cannot be handed to anything that does not know what a Ster artifact
is. The output is deliberately not a Ster format; a merge that produced
something only Ster could read would have converted a portable adapter into an
unportable model.

No decoder is built. Merging rewrites tensors and never runs the model, so it
resolves the same files through the same Hub path and the same architecture
refusal, and maps nothing. The delta `scale * B @ A` (`scale` being `alpha /
rank`, or `alpha / sqrt(rank)` rank-stabilized) is accumulated in
F32 and cast back to whatever the source weight was, so a BF16 checkpoint merges
to a BF16 checkpoint of the same size; accumulating in the source dtype would
round twice and, at BF16's eight bits of mantissa, would quietly discard small
updates. A sharded source whose shards name the same tensor twice is refused
rather than half-merged. A weight-decomposed adapter's rows are then
rescaled to its magnitudes, `m ⊙ (W + ΔW) / ‖W + ΔW‖`, which is the weight
its forward pass used, so the merge is exact for it too.

An adapter for another checkpoint is refused with
`adapter was trained for model "…", current model is "…"`, a width mismatch with
`adapter width {a} does not match model width {b}`, and a reward artifact with
`adapter artifact is a reward model, not a generation adapter` — baking a reward
model's adapters into a checkpoint and dropping its head produces a model that
generates, trained by an objective that never asked it to.

The report records `model`, `model_revision`, `adapter`, `output`, `rank`,
`alpha`, `scale`, `rank_stabilized`, `decomposed`, `targets`, `layers`,
`hidden_size`, `merged_tensors`, `copied_tensors`, `total_tensors`,
`parameters`, `dtype`, and `files`.

## Exporting as a PEFT adapter

`ster tune export --model <MODEL> --adapter <ADAPTER> --format peft --output <DIR>`
keeps the adapter an adapter and writes it in the layout vLLM and `peft` load beside
a base model: `adapter_config.json`, `adapter_model.safetensors` and the base's own
`tokenizer.json`. Nothing is recomputed. Ster's `a: [rank, inputs]` and
`b: [outputs, rank]`, scaled by `alpha / rank`, are PEFT's `lora_A.weight`,
`lora_B.weight` and `lora_alpha / r`; only the names change, and each is named
`base_model.model.<the base checkpoint's projection path>.lora_A.weight` from the same
per-architecture placement `merge` uses. The config records `r`, `lora_alpha`,
`use_rslora`, `use_dora`, `target_modules` (the checkpoint's own projection
names, such as `q_proj`), `layers_to_transform`, `base_model_name_or_path`
and `revision`. A decomposed adapter's magnitudes are written as PEFT saves
them, `base_model.model.<projection path>.lora_magnitude_vector`.

An adapter for another checkpoint and a reward artifact are refused as in a merge. A
projection the base stores fused with others or transposed has no PEFT module of its
own and is refused with `this model stores the <target> projection fused with others,
so PEFT has no module of its own for it; merge the adapter (ster tune merge) instead`;
a GGUF base is refused because PEFT names a safetensors release. The report records
`model`, `model_revision`, `adapter`, `output`, `format`, `rank`, `alpha`,
`rank_stabilized`, `decomposed`, `target_modules`, `layers`, `tensors` and
`files`.

```bash
ster model fixture create --from docs/examples/model/fixture.json --output .build/adapter-fixture
ster tune sft --model .build/adapter-fixture --examples docs/examples/tuning/examples.json --output calm.safetensors \
  --rank 4 --alpha 8 --epochs 1 --learning-rate 0.01 --accumulation 1 --warmup-steps 0 --max-sequence 256 --batch-size 8 --seed 7
ster tune export --model .build/adapter-fixture --adapter calm.safetensors --format peft --output calm-peft
```

The same operation is available as `ster request tune/export`: its body
requires `model`, `adapter`, `output` and `format: "peft"` and its result is
`{"report": {...}}`, not a trainer's path envelope. Format is a declared enum:
an unsupported value is refused before export starts. On Ster Desktop, choose
**Adapter → Export PEFT**, the adapter and output directory; the result names
every written file and the same model, rank, alpha and module metadata.


The [portable consumer journey](qualification/consumers.md#portable-peft-export)
trains and exports an actual adapter, loads it through vLLM's public batch CLI,
requires an observable inference effect and preserves the consumer receipts.

## Evaluation

`ster tune evaluate` scores a checkpoint on held-out examples and writes
nothing. The absence of an optimizer is the point: the number is meaningful
precisely because nothing about the run could have moved to produce it, where a
training loss is measured on the data that produced the gradient and falls
whether or not the model learned anything transferable. `--adapter` attaches a
frozen adapter exactly as `generate --adapter` does, so the score is the score
of the model an operator would actually run; omitting it scores the bare
checkpoint, which is the run an adapter is compared against. It takes the fused
kernels, because no gradient is wanted and paying for the composed forms would
buy an autograd tape that is discarded.

Two aggregates are reported because they answer different questions. `loss` is
total negative log-likelihood over total completion tokens, so long examples
count for more and `perplexity`, its exponential, is comparable with corpus
perplexity anywhere else. `mean_example_loss` weighs each example equally
whatever its length, which is usually what an operator comparing two adapters on
a curated set means. Reporting one and calling it "the" loss would silently pick
a side. The report is `f64` throughout: perplexity is the exponential of a loss
and overflows `f32` at a loss of about 89, which a broken adapter can reach, and
a measurement that reports infinity as a JSON null is worse than useless.

The report records `model`, `model_revision`, `adapter`, `name`, `examples`,
`evaluated`, `skipped_long`, `completion_tokens`, `loss`, `perplexity`,
`mean_example_loss`, `mean_example_perplexity`, `chat_template`, `precision`,
and `entries` — one per example with `index`, `prompt`, `completion`,
`completion_tokens`, `loss` and `perplexity`, so the worst example is a sort
rather than a second run.

Scoring runs none of the trainers' preflight — there is no learning rate, no
epoch count and no optimizer to check — so the two argument checks it does make
sit in `evaluate` itself:
`max_sequence must be at least two tokens, so that one token can predict another`,
and a batch of zero with
`evaluation requires a batch of at least one example`. Both refuse on
`ster request tune/evaluate` as well, because the check is in the function
rather than in the flag.

## What fine-tuning trains, and what it does not do

By default Ster trains no base weight. Weight objectives create low-rank
adapter factors and, for reward training, a scalar head; BiPO creates a
steering direction. `ster tune merge` writes full weights, but it folds a
finished adapter into them rather than training them: `ster tune sft` followed
by `ster tune merge` produces an ordinary full-shaped checkpoint whose update
is constrained by the adapter rank, even when `--targets` and `--layers` cover
every linear layer.

`--full` is the full-parameter fine-tune. On `ster tune sft`, `dpo`, `grpo`
and `decide` it trains every base weight, held and stepped in f32 with AdamW,
creates no adapter, takes no `--rank` or `--alpha`, and writes `--output` as a
checkpoint directory of the source's shape (its weight files with the trained
tensors, cast back to the dtype the source stored, beside its config,
tokenizer and chat template), which `--model` takes. Before the first step it
checks that the decoder computes with the weights a step changes, and refuses
a decoder that copied a weight when it was built. DPO scores its reference
before the first step, so the reference is the model the run started from;
GRPO's KL is measured against a frozen reference, which with `--full` is
`--reference local` (a frozen copy of the base) or `--reference URL` (a
`ster serve` of the base). Reward modeling and BiPO do not take `--full`.
Shared by several ranks, a full run keeps on each rank only the optimizer
moments of the weights it owns, and can split every projection across
`--tensor-parallel` ranks and store only each rank's shard of it with
`--shard-parameters` ([distributed training](distributed.md)).

Training runs where the rest of Ster runs: it loads no gateway, spends no quota,
touches no credential, and writes nothing but the artifact it was asked for, and
no training is hosted. A run is one process unless it is started as several:
`--world-size`, `--world-rank` and `--rendezvous` share every objective's steps
among processes on one machine or several, which average their gradients over
TCP, or over NCCL on CUDA in a build with the `nccl` feature
([distributed training](distributed.md)). The operator starts every rank; no
other product places one for Ster. There is no judge model and no
LLM-as-critic anywhere in the loop: `tune grpo` takes its reward from a reward
model you trained or from a deterministic function, and if you want a hosted
model's opinion, that is `pairs synthesize --generator brama` producing
training data, not a grader wired into a gradient. `--batch-size` folds rows
into one padded forward, and the padding mask is what keeps that honest.

Every `ster tune` primitive is an operation of `ster request`, including BiPO,
decision training and PEFT export, with the same argument types and execution
functions as its CLI leaf. Bodies use camelCase fields and results retain their
native report schemas ([desktop requests](../desktop-requests.md)).
Ster Desktop's Tune and Adapter menus expose those primitives. A trained reward
model becomes the policy's reward source rather than an invalid generation
adapter; a BiPO direction becomes steering rather than invented weight factors.

## Artifact contract

A steering artifact records:

- schema version and product identity;
- model id and resolved model revision;
- the precision the base weights were mapped at, and whether the pairs were
  read through the model's own chat template;
- trait, training method, and hidden width;
- layer-indexed normalized directions;
- training accuracy and projection margin;
- a `metadata` map, which is where `optimize` records how it chose.

`precision` is `"f32"`, `"f16"` or `"bf16"`, spelled exactly as `--precision`
spells it. `chat_template` is `"applied"`, `"absent"` or `"off"`, the same three
words an adapter sidecar records at `train.chat_template`, so one comparison
reads both kinds of artifact. Both are top-level fields, additive and
defaulted, which is why the schema version does not move: an artifact written
before they existed loads with `null` in both, means exactly what it meant, and
disagrees with nothing. Neither is a `metadata` entry, deliberately —
provenance the product wrote has to stay distinguishable from notes the
operator wrote.

Ster refuses an artifact trained for a different model, vector width, schema, or
product. This prevents a plausible-looking vector from being applied to the
wrong residual stream.

It also refuses the other product's document, in both directions. `generate`
takes `--vector` and `--adapter` side by side, and crossing them used to escape
as serde's own message — "missing field `rank` at line 1 column 207003", which
names a field of the type that failed to parse, a byte offset into a file nobody
will open, and nothing about the mistake that was actually made. Each loader now
recognises the other's document before parsing its own:

```text
direction.json is a LoRA adapter sidecar, not a steering artifact: it carries rank and targets where a steering artifact carries trait_name and vectors
direction.json is a steering artifact, not a LoRA adapter sidecar: it carries trait_name and vectors where an adapter sidecar carries rank and targets
```

The first comes from the steering loader, the second from the adapter loader,
and the leading token is the path that was read. Recognition costs one
`serde_json::Value` parse on a path that was about to parse the same bytes
anyway, and it is deliberately narrow: a steering artifact is a `trait_name`
and a set of `vectors`, an adapter sidecar is a `rank` and a set of `targets`,
neither has ever carried the other's pair, and a document carrying neither goes
on to the real loader and gets the real parse error.

