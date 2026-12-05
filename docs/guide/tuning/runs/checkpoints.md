# Checkpoints, resuming a run and reproducibility

Part of [fine-tuning](../fine-tuning.md).

## Checkpoints and resuming a run

All trainers take `--checkpoint <DIR> --checkpoint-every <STEPS>`, and write
their state into
`DIR` after every `STEPS`-th optimizer step: the trained tensors (a reward run's
head among them), both AdamW moments of each, the learning rate of every step
taken, where the run stands (epoch or iteration, steps taken, steps taken in
this pass, the running loss totals — for `dpo` and `reward` their accuracy, tie
and score totals too; for `grpo` the count of completions drawn, which seeds
the next draw, the totals of the iteration in progress and every finished
iteration) and a fingerprint of what the run was started from — the model and
its revision, a digest of the examples, pairs or prompts file, the
chat-template choice, the precision, every training option (`--max-grad-norm`
among them) and the seed, and for `grpo` the reward source — a reward
artifact by the digest of its safetensors file and of its sidecar, so an
artifact trained again at the same path is refused rather than taken for the
one the run started with; a scorer or an environment by its address — and the
model playing the user; a run shared by several ranks adds its world size, and a
`--full` run says so. Rank 0 alone writes the checkpoint of a shared run
([distributed training](../distributed.md)). Each checkpoint is
written under a unique temporary attempt name, its files and directory
flushed to the disk (`fsync`) before it is renamed into its completed
directory, `DIR/<checkpoint>`. `DIR/latest` selects that directory and is
itself flushed and renamed into place, and the run directory is flushed after
each rename; only after the pointer is on the disk does Ster remove the
checkpoint it replaces. A process stop or a power cut before publication
leaves the previous checkpoint selected and whole.
Interrupted temporary or unpublished directories can remain, but cannot
collide with a later attempt to save the same step. Directory names are not
step identifiers: read `state.json` for the saved position. Giving one of the
two flags without the other is a usage error naming the missing one (exit 2),
and `--checkpoint-every 0` is refused as no step count.

`--checkpoint-after <MILLISECONDS>`, in place of the two flags, checkpoints by
working time: into the `--resume` directory the run continues, or a new
`~/.ster/runs/<started>-<pid>/`, after the first step that ends that much work
past the last checkpoint (the start, for the first). Across several ranks rank
0's clock decides and every rank is told. No interval is assumed: a run given
none of these flags keeps no checkpoint, and a run that stops then loses every
step it took.

Every checkpoint `latest` names is also sent off the host, by rank 0, to
Stado's object store as `stado://ster/runs/<DIR's name>/<checkpoint>/`, then
`latest` beside it; what an earlier checkpoint of the run left there is then
removed. A send that fails is said and the run goes on, the checkpoint being
on the host. `--resume <DIR>` on a host that does not hold `DIR` fetches the
newest checkpoint sent under `DIR`'s name into it first; a fetch Stado cannot
answer is `ster.tune.resume.checkpoint-unfetched` (exit 69).

A checkpoint rank 0 wrote whole resumes on any number of ranks and any
`--tensor-parallel` or `--shard-parameters` split: each rank cuts its own
piece from the whole tensors, so the world size and split it was written
with are recorded but not compared. One written with `--sharded-checkpoint`
holds each rank's own piece and resumes only on the world size and split it
was written with.

`--resume <DIR>` continues the stopped run from `DIR/latest`. Ster owns the
optimizer for this (`tune::checkpoint::optimizer`, the same AdamW update as
Candle's, whose moments Candle keeps private), so the resumed run steps with
the moments the stopped one had: it replays the shuffles of the epochs it
skips, skips the steps already taken, and ends with the same adapter and the
same losses as a run that never stopped. A resumed `grpo` run draws exactly the
completions the stopped run would have drawn next, because the draw count is
carried; a reward that answers differently on a second call (an outside scorer
whose service changed) is the one thing a checkpoint cannot replay. The run
being started must be the
run that wrote the checkpoint; otherwise it is refused before a step is
taken:

- `checkpoint <DIR>/<checkpoint> belongs to another run, so continuing it would train an adapter no single run produced: <field> was <old> and is <new>; …`, naming every field that differs;
- `--resume <DIR> holds no checkpoint: no latest pointer in it names one, …`;
- `reading <DIR>/latest, which names the newest checkpoint: it names "<name>", which is not one step directory inside <DIR>` when the pointer escapes the checkpoint directory or does not name a checkpoint;
- `reading checkpoint state <DIR>/<checkpoint>/state.json: the step directory latest names holds no state.json: …`, a state that is not JSON (`reading the checkpoint state …: it is not JSON, …`), or `… says it is "<kind>", not a ster tune checkpoint`;
- `<DIR>/<checkpoint>/tensors.safetensors holds no <part>/<tensor>, which this run trains`, or `… holds <name>, which this run does not train`.

The report of a resumed run carries `resumed_from` (the step it continued
from) and every report carries `checkpoints` (the steps after which one was
written).

Decision training adds its permutation setting and labelled-decision digest
to the fingerprint. [BiPO](../../steering/methods/bipo.md#checkpoints-and-resuming-a-run)
records its direction and corresponding optimizer state.

The request API uses the same `checkpoint`, `checkpointEvery` and `resume`
fields on every trainer. A directory without its step count, or a step count
without its directory, is refused before execution. Ster Desktop's Checkpoints
section sends those fields for every Tune objective. A run started from one
surface resumes through the other because both deserialize the same inputs
and execute the same training implementation.

The real lifecycle journey is
`node --env-file=.build/qualification.env tests/tuning/journeys/checkpoints.mjs`.
It trains every objective from explicit declarations, observes atomic
checkpoint-pointer publication, interrupts the actual writer with SIGTERM and
resumes through the native request frontend. Final tensors and loss must match
uninterrupted training. A completed process or a checkpoint at the final step
does not qualify as interruption evidence.

The journey also protects a valid unreferenced older-format attempt, checks
mismatched-run, incomplete-setting and missing-state refusals, and exercises
an escaping pointer that actually resolves to a valid owned checkpoint outside
the checkpoint root. Receipts, persisted state and final comparisons remain
under `.build/tuning/checkpoints/`; see the
[required inputs and interpretation](../qualification/consumers.md#checkpoint-lifecycles).

## Reproducibility

A Ster run reproduces itself: the same command, at the same `--seed`, against
the same checkpoint, writes the same numbers and the same adapter bytes, and
`--batch-size 1` reproduces every run recorded before batching existed byte for
byte. Changing `--batch-size` changes the run, for two independent reasons: a
larger batch puts different examples in the same optimizer step, and the
floating-point sums inside a batched forward associate in a different order.
Neither is a defect and neither is a loss of reproducibility — every batch size
reproduces itself.

`--batch-size` counts examples for `sft` and `evaluate`, pairs for `dpo`,
`bipo` and `reward`, and expanded answer-order rows for `decide`. A pair is two
sequences. A batch of one is one row per
forward whatever the unit, so a preference pair's two sides go through the model
as two separate one-row passes — which is what makes the byte
identity above hold. `--accumulation` keeps counting forwards, so a step sees up
to `batch-size * accumulation` rows.

`--precision f32` is byte-identical too, across both the batching and the
precision work: `sft`, `dpo` and `reward` on the toy checkpoint at
`--seed 7 --epochs 2 --layers all`, run through the pre-precision binary and
through the current one at `--precision f32 --batch-size 1`, produce adapters
with identical SHA-256 digests. Those comparisons predate the learning-rate
schedule decaying to zero: runs recorded before it decayed to a tenth of the
base rate, so an adapter trained today at the same settings differs from one
of them whenever the run had steps after its warmup.
