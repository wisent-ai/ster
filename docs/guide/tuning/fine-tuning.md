# Fine-tuning

What `ster tune` trains, what a run needs before it starts, and what it
records about itself. The training objectives are in
[objectives](objectives/README.md); reading and folding a trained adapter is in
[adapters](adapters.md). The [README](../../../README.md) links here from its
command list.



`ster tune` declares the training primitives and the operations on their
artifacts. Each leaf has its own required inputs:

```text
ster tune sft --model <MODEL> --examples <EXAMPLES> --output <OUTPUT>
              --rank <R> --alpha <A> --epochs <N> --learning-rate <LR>
              --accumulation <N> --warmup-steps <N> --max-sequence <TOKENS> --batch-size <N> --seed <SEED>
              [--revision <REVISION>] [--device cpu] [--targets query,value]
              [--layers all] [--chat-template auto|off] [--reasoning-loss keep|mask]
              [--precision f32|f16|bf16]
              [--max-grad-norm <NORM>]
              [--checkpoint <DIR> --checkpoint-every <STEPS>] [--resume <DIR>]
ster tune dpo --model <MODEL> --pairs <PAIRS> --output <OUTPUT>
              --rank <R> --alpha <A> --beta <B> --epochs <N> --learning-rate <LR>
              --accumulation <N> --warmup-steps <N> --max-sequence <TOKENS> --batch-size <N> --seed <SEED>
              [--revision <REVISION>] [--device cpu] [--targets query,value]
              [--layers all] [--loss dpo|ipo]
              [--chat-template auto|off] [--precision f32|f16|bf16]
              [--max-grad-norm <NORM>]
              [--checkpoint <DIR> --checkpoint-every <STEPS>] [--resume <DIR>]
ster tune bipo --model <MODEL> --pairs <PAIRS> --output <OUTPUT>
               --layer <LAYER> --strength <STRENGTH> --beta <B> --epochs <N>
               --learning-rate <LR> --accumulation <N> --warmup-steps <N>
               --max-sequence <TOKENS> --batch-size <N> --seed <SEED>
               [--revision <REVISION>] [--device cpu] [--loss dpo|ipo]
               [--chat-template auto|off] [--precision f32|f16|bf16]
               [--max-grad-norm <NORM>]
               [--checkpoint <DIR> --checkpoint-every <STEPS>] [--resume <DIR>]
ster tune reward --model <MODEL> --pairs <PAIRS> --output <OUTPUT>
                 --rank <R> --alpha <A> --epochs <N> --learning-rate <LR>
                 --accumulation <N> --warmup-steps <N> --max-sequence <TOKENS> --batch-size <N> --seed <SEED>
                 [--revision <REVISION>] [--device cpu] [--targets query,value]
                 [--layers all] [--chat-template auto|off]
                 [--precision f32|f16|bf16]
                 [--max-grad-norm <NORM>]
                 [--checkpoint <DIR> --checkpoint-every <STEPS>] [--resume <DIR>]
ster tune grpo --model <MODEL> --prompts <PROMPTS> --output <OUTPUT>
               --group <N> --iterations <N> --beta <B> --rank <R> --alpha <A>
               --learning-rate <LR> --accumulation <N> --warmup-steps <N> --max-new-tokens <N>
               --temperature <T> --top-p <P> --max-sequence <TOKENS> --seed <SEED> --turns <N>
               --rollout-batch <N> --kv-block-tokens <TOKENS> --kv-blocks <N>
               [--revision <REVISION>] [--device cpu] [--reward length]
               [--user-model <MODEL>] [--user-revision <REVISION>]
               [--environment <URL>]
               [--targets query,value] [--layers all]
               [--chat-template auto|off] [--precision f32|f16|bf16]
               [--max-grad-norm <NORM>]
               [--checkpoint <DIR> --checkpoint-every <STEPS>] [--resume <DIR>]
ster tune decide --model <MODEL> --examples <EXAMPLES> --output <OUTPUT>
                 --rank <R> --alpha <A> --epochs <N> --permutations <N>
                 --learning-rate <LR> --accumulation <N> --warmup-steps <N>
                 --max-sequence <TOKENS> --batch-size <N> --seed <SEED>
                 [--revision <REVISION>] [--device cpu] [--targets query,value]
                 [--layers all] [--chat-template auto|off] [--precision f32|f16|bf16]
                 [--max-grad-norm <NORM>]
                 [--checkpoint <DIR> --checkpoint-every <STEPS>] [--resume <DIR>]
ster tune merge --model <MODEL> --adapter <ADAPTER> --output <DIR>
                [--revision <REVISION>] [--device cpu]
ster tune export --model <MODEL> --adapter <ADAPTER> --format peft --output <DIR>
                 [--revision <REVISION>] [--device cpu]
ster tune evaluate --model <MODEL> --examples <EXAMPLES>
                   --max-sequence <TOKENS> --batch-size <N>
                   [--revision <REVISION>] [--device cpu] [--adapter <ADAPTER>]
                   [--chat-template auto|off] [--precision f32|f16|bf16]
ster tune inspect <ARTIFACT>
```

Every training number that applies to the selected objective is the caller's:
rank, alpha, epochs, learning rate, accumulation, warmup steps, sequence limit,
batch size, seed, beta, layer, strength, group size, iterations, token budget,
temperature, nucleus mass, assistant turns and decision permutations. Omitting
one is a usage error naming the flag, and the native body refuses the same
missing field before execution. A zero warmup or a request for every cyclic
answer order is still an explicit choice, not an omitted numeric field.
Each report records the values the run used.

## Checkpoints, resuming a run and reproducibility

`--checkpoint`, `--checkpoint-every` and `--resume`, every refusal of a
resumed run, the lifecycle journey, and how a run reproduces itself at a
seed, batch size and precision are in [checkpoints](runs/checkpoints.md).

## Long contexts

Two flags fit a longer context into the same device, each exact to
floating-point tolerance against the run without it. Neither is on unless
asked for; without them every pass is the one recorded above, byte for byte.

- `--attention-query-tile Q --attention-key-tile K`, taken by every `ster
  tune` trainer, `ster generate` and `ster serve`, computes every attention
  in tiles of `Q` queries by `K` keys with an online softmax — FlashAttention's
  algorithm (Dao et al., 2022, <https://arxiv.org/abs/2205.14135>), with
  FlashAttention-2's backward (Dao, 2023, <https://arxiv.org/abs/2307.08691>),
  written in Candle's own operations so every device runs it. The `[queries,
  keys]` score matrix is never formed, forward or backward: a pass holds one
  `[batch, heads, Q, K]` block of scores at a time, and keeps only the output
  and one log-sum-exp per query for the backward pass, which recomputes each
  tile. The causal mask, sliding windows, chunked attention, sinks, ALiBi,
  softcaps and grouped queries are applied tile by tile exactly as the whole
  matrix applies them, and a tile its mask hides whole is skipped. Nor is any
  `sequence²` mask built: a batch of rows of uneven lengths, right-padded to
  one width, is masked per row from its length — a real token sees what a
  lone sequence would, filler sees every real token and nothing past them —
  so a tile of keys past every row's end is skipped too. A prompt pass reads
  its prompt in tiles, and each decoding step attends from its one query over
  the cache's keys in tiles, skipping those outside a sliding window. A model
  whose attention forms each query's scores over every key in one matrix the
  tiles do not compute — Inkling's relative-distance attention, whose bias is
  learned per query, DeepSeek-V4's compressed attention, and the sparse
  indexers of DeepSeek Sparse Attention and MiniMax Sparse Attention — is
  refused under the flags (`ster.model.memory.tiles-unsupported`) rather
  than run with whole matrices.
- `--checkpoint-activations` keeps only each layer's input during a training
  pass and runs the layer again during the backward pass (Chen et al., 2016,
  <https://arxiv.org/abs/1604.06174>), so a pass holds one layer's
  activations at a time where it held all of them, for one more forward of
  each layer. The trained tensors a layer reaches are attached to its rerun
  as one flattened F32 copy, kept until the backward pass: an adapter's few
  thousand values per layer, but under `--full` the layer's own weights, so a
  checkpointed full run holds a second copy of the trained weights. A model
  whose layers carry streams beside the hidden state (Gemma 3n's AltUp,
  DeepSeek-V4's hyper-connections, Kimi-K3's attention residuals) is refused
  (`ster.model.memory.checkpoint-unsupported`), and so is one whose trained
  layers leave keys and values or a shortcut for a later layer (Gemma 4's
  key-value sharing, IQuest-LoopCoder, LongCat-Flash;
  `checkpoint-crossing`): the rerun of a layer reads only its input, and the
  gradient a later layer sends back through what it was left would be lost.
  A T5 checkpoint takes neither flag (`memory-causal-only`).

`tests/tuning/memory/tiles.sh` and `tests/tuning/memory/checkpointing.sh`
train the fixture and tiny random Hub checkpoints with and without each flag,
one example at a time and in padded batches, and require the same losses and
the same adapter values; `tiles.sh` also requires `ster generate` to answer
the same greedy text in tiles as whole.

## What trains, and what does not

Weight objectives train adapters, with a scoring head added for reward training.
BiPO instead trains a direction at one residual-stream layer; its base remains
frozen too. Base weights are mapped read-only and are not registered as optimizer
variables, unless the run says `--full`, which registers every base weight
instead and creates no adapter ([full-parameter runs](distributed.md#full-parameter-runs)).
The optimizer receives the explicitly registered trainable tensors;
a reward run adds its scalar head to that set. Each weight adapter is a
pair of factors: `A` is drawn from a normal with mean zero and standard
deviation `1/rank`, and `B` is zeros, so the low-rank update is exactly zero
before the first step. A fresh adapter is the identity, and training starts from
the base model's own behaviour rather than from noise injected into every
projection.

That identity is load-bearing rather than cosmetic, because it makes the frozen
reference free. Two objectives need to compare the policy against the model it
started as — the preference losses against a reference log-probability, the
policy gradient against a KL — and since `B` starts at zero the base weights
*are* that model. Ster reaches it by skipping the low-rank update at every
projection for one pass, which costs one enum comparison per projection instead
of a second multi-gigabyte checkpoint. It also gives each objective a free
correctness check: with an identity adapter the reference and the policy agree
exactly, so the first step's loss is a known constant, and each section below
says which one.

Three mechanics are shared and each is deliberate rather than unfinished.
`--batch-size` sequences go through each forward pass and `--accumulation` of
those forwards are folded into one `AdamW` step from their scaled losses, so a
step sees up to `batch-size * accumulation` rows; a batch size of one row per
forward is what reproduces every run recorded before batching existed. A
batched forward right-pads its rows and masks every padded key out of every
real query, which is what makes stacking sequences of different lengths safe —
before that mask existed it would have trained the adapter on whatever filler
the shorter rows carried, silently, under a loss that still looked reasonable.
The KV cache is off while training, because the whole sequence goes through in
one pass, because a cache would keep the previous sequence's keys and values
inside this one's autograd graph, and because one cache cannot hold rows that
end in different places. The learning rate ramps linearly over
`--warmup-steps` steps and then decays on a cosine to zero, as SGDR (Loshchilov
and Hutter, 2017) and Hugging Face's `get_cosine_schedule_with_warmup` do; the
progress counts steps taken, so the last step still learns. With
`--max-grad-norm <NORM>` every trainer clips each step's whole gradient
before AdamW reads it, as PyTorch's `clip_grad_norm_` does inside
Transformers' `Trainer` and TRL: the gradients of every trained tensor are
one vector, and when its L2 norm exceeds `NORM` every gradient is scaled by
`NORM / norm`, keeping the step's direction. There is no built-in bound:
left out, every gradient is stepped as computed, and the checkpoint
fingerprint records which (the `grpo` report also names it as
`max_grad_norm`). A bound that is not a finite number
above zero is refused before anything is read, and a gradient whose norm is
not finite is refused with `the whole gradient of the step's loss has a norm
that is not a finite number` before any tensor moves.

`--targets` names the projections that carry an adapter — `query`, `key`,
`value`, `output`, `gate`, `up`, and `down` — and accepts either the short name
or the Hugging Face spelling, `q_proj` and `k_proj` and the rest. `--layers`
takes `all`, a comma list, or a half-open range such as `8..16`, exactly as
everywhere else in Ster. `--seed` fixes a whole run: it seeds both the
per-traversal shuffle and the draw that fills every `A`, so the same command
writes a byte-identical adapter twice. The draw is taken from Ster's own
generator rather than Candle's initialiser, because the CPU device refuses to be
seeded at all and an adapter nobody can reproduce is not an artifact. A sequence
longer than `--max-sequence` is skipped rather than truncated, with one progress
line naming it, in every objective: a cut sequence is a different sequence.

Each weight-training objective writes `<name>.safetensors` holding the
factors under the names `layers.{layer}.{target}.a` and
`layers.{layer}.{target}.b`, and `<name>.json` beside it carrying
`schema_version`, `product`, `kind`, `model`, `model_revision`, `rank`, `alpha`,
`targets`, `layers`, `hidden_size`, and the run's own report — so a trained
adapter always carries the run that produced it. `ster tune inspect` prints that
document with every tensor name and shape beside it, and loads no model to do
it.

BiPO writes its learned direction as a steering JSON artifact instead; it has
neither LoRA rank nor projection factors. Use it as a steering direction, not
as `--adapter`.


An artifact says what it is, and applying it where it does not belong is a
refusal rather than a wrong answer. `ster generate --adapter <FILE>` attaches a
frozen adapter while the weights are mapped, so every token is generated
through the adapted projections; an adapter trained for another checkpoint is
refused with `adapter was trained for model "…", current model is "…"`, a width
mismatch with `adapter width {a} does not match model width {b}`, a reward
artifact with `adapter artifact is a reward model, not a generation adapter`,
and a path that is not there with `failed to read adapter <path>`. The same
four checks guard `tune merge` and `tune evaluate`, and `tune grpo --reward`
runs them in the other direction, refusing a generation adapter with
`adapter artifact is a generation adapter, not a reward model`.


## Consumer qualification

[Tuning consumer qualification](qualification/consumers.md) documents the
revision-bound BiPO and portable PEFT export journeys, explicit experiment
inputs, real vLLM dependency and retained evidence.
