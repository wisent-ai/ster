# Training across processes and every base weight

One `ster tune` run can be shared by several processes, on one machine or
several, and a run can train every base weight rather than adapters. Both
are flags of the trainers; nothing else about a run changes.

## Data-parallel runs

Every trainer (`sft`, `dpo`, `bipo`, `reward`, `grpo`, `decide`) takes the
same four flags. Start one process per rank, each with the same command,
data and model except its `--world-rank`:

```bash
ster model fixture create --from docs/examples/model/fixture.json --output .build/ranks-fixture
for rank in 0 1; do
  ster tune sft --model .build/ranks-fixture --examples docs/examples/tuning/examples.json \
    --output calm.safetensors --rank 4 --alpha 8 --epochs 1 --learning-rate 0.01 \
    --accumulation 2 --warmup-steps 0 --max-sequence 256 --batch-size 2 --seed 7 \
    --world-size 2 --world-rank "$rank" --rendezvous [::1]:29500 --rank-timeout 600 &
done
wait
```

- `--world-size N` is how many processes share the run.
- `--world-rank R` is this process's rank, from 0 to N − 1.
- `--rendezvous host:port` is where rank 0 listens and every other rank
  connects. Rank 0 must be able to listen there and every rank to reach it.
- `--rank-timeout SECONDS` is the longest one rank waits for another, at the
  rendezvous and at every step. Give it room for the slowest step and
  checkpoint of the run; a rank that waits longer fails the run.

A step is the same step on one process or many. Its batch is the
`--batch-size` × `--accumulation` units the epoch's shuffle put there,
exactly as on one process; rank `r` takes the step's positions `r`, `r + N`,
`r + 2N`, …, so the shards are disjoint, cover the step, and depend on the
step and the rank alone (a step sorted by length deals each rank rows of
nearly the same lengths). Each rank divides its units' losses by the same
constant one process divides by and multiplies its loss by N, which makes
its gradient its shard's estimate of the whole step's; the ranks then
average their gradients in a ring all-reduce (a reduce-scatter and an
all-gather, each rank sending `2 (N − 1) / N` of the gradient). Each segment
is summed once, on one rank, and copied to the others, so every rank clips
the same gradient and takes the same AdamW step, and the ranks hold the same
weights bit for bit. Against one process over the whole batch, the weights
differ only where float addition associates differently: a shard pads its
rows to another width and its losses are summed in another order. No test
holds two ranks to one process within a tolerance yet: the unit tests that
did ran inside the library, which the test contract refuses, and were
removed.

Rank 0 writes the checkpoints and the artifact; every other rank answers the
same document with its own report and writes nothing. Each rank's report
(losses, accuracies, rewards) covers its own shard of every step, and the
artifact carries rank 0's. A checkpoint records the world size in its
fingerprint, so it resumes only at the world size that wrote it, and every
rank reads the checkpoint `--resume` names: give every rank a directory it
reaches at the same path. A document shared by several ranks adds
`world_size` and `world_rank`.

Policy optimization shards the prompts of each step the same way; each rank
samples the groups of its own prompts.

### Over TCP or NCCL

The ring is plain TCP: each rank holds one connection to the next rank and
one from the one before, and sends its gradient while it receives its
predecessor's, so no buffer size can deadlock it. Built with the Cargo
feature `nccl` (which implies `cuda`), a run on CUDA
devices averages over NCCL instead, on the stream Candle computes on, so
gradients never leave the device; the ring still carries the NCCL
identifier and meets the ranks before every collective, because NCCL waits
on a missing rank without a bound and `--rank-timeout` should still name it.
NCCL's one communicator spans the world, so a collective of a smaller group
(below) runs over its own TCP ring.

### When a rank fails

A failure of one rank fails every rank, each naming the rank that failed. A
rank that refuses, panics or is killed closes its connections, and a rank
that ends before the run did tells the next one so; a rank that hears it, or
whose neighbour's connection breaks, tells the rank after it before it
stops, so the failure travels around the ring. A rank that stops answering —
a stopped process, a lost link — is named by the rank that waited
`--rank-timeout` on it (`rank-silent`, exit 69). Ranks started with
different worlds, two processes with one rank, and ranks training different
tensors are refused at the rendezvous or at the first step. Every cause is on
[How tuning fails](../errors/tune.md#ster-tune-ranks-rank-outside), from `rank-outside` on.

## Full-parameter runs

`--full` on `ster tune sft`, `dpo`, `grpo` and `decide` trains every base
weight instead of adapters:

```bash
ster tune sft --model .build/ranks-fixture --examples docs/examples/tuning/examples.json \
  --output .build/calm-full --full --epochs 1 --learning-rate 0.0001 --accumulation 2 \
  --warmup-steps 0 --max-sequence 256 --batch-size 2 --seed 7
```

The weights are read as an adapter run reads them, then registered as
trained variables in f32, which is why `--full` takes only `--precision f32`:
a half-precision weight rounds an update below its own ulp to nothing. The
decoder holds the variables themselves, so a step changes what the next
forward computes with. Before the first step the run checks that this holds
for every tensor the decoder computes with, from the graphs of two forward
passes, and refuses a decoder that copied a weight when it was built
(`full-stale`), and that every trained weight has a name the source's weight
files store (`full-unstored`). `--output` is a checkpoint directory: the
source's weight files with every trained tensor, cast back to the dtype the
source stored, beside its config, tokenizer and chat template, as
`ster tune merge` writes one. A GGUF source is refused (`full-gguf`).

DPO scores its reference before the first step, so with `--full` the
reference is the model the run started from. GRPO's KL is measured against
a frozen reference: with adapters, the base with the adapters skipped;
with `--full`, which trains the base, `--reference local` (a frozen copy of
the base, split and sharded across the ranks as the policy is) or
`--reference URL` (a `ster serve` of the base, read through
`/v1/ster/score`). A full run with `--beta` above 0 and neither is refused
(`full-reference`). Reward modeling and BiPO do not take `--full`.

### Sharded optimizer moments

Shared by several ranks, a full run shards AdamW's moments (ZeRO stage 1,
Rajbhandari et al., 2020): every trained tensor is owned by exactly one rank
of its data-parallel group, dealt largest first to the rank that owns the
fewest parameters so far, so no rank owns more than one tensor's worth
beyond another. Each rank keeps only its own tensors' moments, steps only
those after the gradients are averaged, and the ranks then gather each
other's updated weights, so every rank again holds every weight.

## Splitting and sharding the weights

A full run's ranks are laid out as a mesh: `--tensor-parallel T` adjacent
ranks split every projection between them, and `--world-size` is `D × T`,
rank `t + T · d` at tensor coordinate `t` of data-parallel group `d` — the
rank order of Megatron-LM and of Zrodlo's pretraining mesh, so a model laid
out one way in pretraining is laid out the same way here. Every group of
ranks that exchanges values — the world, each tensor-parallel group, each
data-parallel group — is a ring of its own, linked at the rendezvous; ranks
started with different splits are refused there (`split-disagrees`), and a
world the split does not divide before it (`mesh-indivisible`).

```bash
for rank in 0 1 2 3; do
  ster tune sft --model .build/ranks-fixture --examples docs/examples/tuning/examples.json \
    --output .build/calm-split --full --epochs 1 --learning-rate 0.0001 --accumulation 2 \
    --warmup-steps 0 --max-sequence 256 --batch-size 2 --seed 7 \
    --world-size 4 --world-rank "$rank" --rendezvous [::1]:29500 --rank-timeout 600 \
    --tensor-parallel 2 --shard-parameters &
done
wait
```

### Tensor parallelism

With `--tensor-parallel T` the query, key, value, gate and up projections
are split by their output rows and the attention output and down
projections by their input columns (Shoeybi et al., Megatron-LM,
arXiv:1909.08053, section 3). Each tensor-parallel rank holds its own heads
and its own slice of the feed-forward's width, and its decoder is built
from a config whose head counts and widths are its slice's; the parts a
row-parallel projection computes are summed across the group (Megatron's
`g`), and the gradient of a column-parallel projection's input is summed
backward (Megatron's `f`), so every rank of a group holds the same hidden
states and the same gradient of every weight it holds whole. A Mixtral
layer splits each expert the same way and routes alike on every rank.
The ranks of one group train on the same rows: a step's batch is dealt
among the data-parallel groups.

Families the split cannot divide are refused by what they have
(`tp-unsplittable`): fused query, key and value projections, multi-head
latent attention, recurrent layers, a fused gate and up projection, norms
over the whole projection, per-head sinks or ALiBi slopes, attention
gates, mixtures of experts other than Mixtral's, and layers of their own
head counts. Head counts or widths the split does not divide are refused
too (`tp-indivisible`).

### Sharded parameters (ZeRO stage 3)

With `--shard-parameters` each data-parallel rank stores only its shard of
every projection's weight (of its tensor-parallel slice, with
`--tensor-parallel`), the moments of that shard and its gradient. A
projection gathers its weight from the other ranks' shards when the forward
pass reads it and again when the backward pass does, and drops it between,
so no rank holds a whole weight but the one it is computing; the gradient
of the whole weight is cut into the ranks' shards, this rank's kept and
every other one sent to the rank that stores it. A rank answers the others
from a thread of its own, so ranks whose shards of a step hold different
rows, numbers of forward passes or experts' tokens never wait on each
other's passes; once its backward pass ends a rank flushes what it sent and
meets its group, and every shard then holds the sum of every rank's
gradient of it. Norms, embeddings, the head and routers are held whole,
their moments sharded as above.

Every split or sharded projection is reached through one function
(`model::attention::project`); before the first step one forward pass
checks that every one of them was read through it (`parallel-unreached`).
No test holds two tensor-parallel ranks, two ranks sharding their
projections, or two groups of two doing both, to one process yet; the
unit tests that did ran inside the library and were removed.

### Checkpoints and the trained weights

A checkpoint of a split or sharded run is put together whole on rank 0:
every rank sends its slices, shards and the moments it owns, and rank 0
writes the f32 master weights and both moments of every tensor in the
source's shapes, as a single process writes them. With
`--sharded-checkpoint` every rank writes what it holds into a
`rank-R.safetensors` of its own beside a `manifest.json` rank 0 writes of
how each tensor is cut, so no rank holds the whole model. A checkpoint
records the world size, `--tensor-parallel` and `--shard-parameters` in its
fingerprint and resumes on the mesh that wrote it, each rank reading its own
piece. The weights are cast to the dtype the source stored them in only
when `--output` is written. No test holds every rank to its own bits after
resuming from either yet.

### Policy optimization across ranks

A `ster tune grpo --full` run samples its rollouts through a rollout server
with `--rollout-server URL --weights-token-env NAME --rollout-weights DIR`:
a `ster serve --weights-token-env NAME` of the same model
([serving](../start/serve.md#distributed-rl)). Before each step's
rollouts but the first, rank 0 puts the policy together, writes it as a
checkpoint directory under `DIR`, and pushes its path as the policy
version that is the number of steps taken; the server answers each rollout
with its tokens, the log-probability of each at the sampling temperature
and the version that drew it, which the loss weighs every token by. A run
with `--shard-parameters` needs one (`sharded-sampling`); every
tensor-parallel group's first rank samples and passes the draws on. A
split run's rewards must come from a source every rank reads alike — the
length reward or a reward artifact (`parallel-external`). Prompts with
images are not sent to a server (`remote-images`). Every cause is on
[How tuning fails](../errors/tune.md#ster-tune-parallel-mesh-indivisible),
from `mesh-indivisible` on.
