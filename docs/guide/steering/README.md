# Steering

Choosing a direction, reading what it is, and what it costs to fit one out of
the format it will be used in. The [README](../../../README.md) links here from
its command list.



The steering half of Ster reads hidden states, fits directions from them,
scores and compares those directions, and adds them during generation. Every
operation on a steering artifact is a verb of `ster vector`; generating and
exporting states sit beside it:

```text
ster vector train --model <MODEL> --pairs <PAIRS> --output <OUTPUT>
                  [--revision <REVISION>] [--device cpu|metal|cuda|cuda:N] [--layers all]
                  [--method caa|pca|logistic|median|lda|random] [--seed <S>]
                  [--position last|mean|answer-mean] [<ESTIMATOR SETTINGS>]
                  [--chat-template auto|off] [--precision f32|f16|bf16]
ster vector optimize --model <MODEL> --pairs <PAIRS> --output <OUTPUT> --holdout <FRACTION>
                     [--revision <REVISION>] [--device cpu] [--layers all]
                     [--positions <P,P,...>] [<ESTIMATOR SETTINGS>]
                     [--strengths <S,S,...> --batch-size <N> --max-sequence <TOKENS>
                      [--neutral <PROMPTS> --neutral-tokens <N>]]
                     [--chat-template auto|off] [--precision f32|f16|bf16]
ster vector curve --model <MODEL> --pairs <PAIRS> --method caa|pca|logistic|median|lda
                  --holdout <FRACTION> --sizes <N,N,...> [--layers all]
                  [--position last|mean|answer-mean] [<ESTIMATOR SETTINGS>]
                  [--revision <REVISION>] [--device cpu]
                  [--chat-template auto|off] [--precision f32|f16|bf16]
ster vector evaluate --model <MODEL> --pairs <PAIRS> --vector <VECTOR>
                     [--strengths <S,S,...> --batch-size <N> --max-sequence <TOKENS>
                      [--neutral <PROMPTS> --neutral-tokens <N>]]
                     [--revision <REVISION>] [--device cpu]
                     [--chat-template auto|off] [--precision f32|f16|bf16]
ster vector inspect <ARTIFACT>
ster vector compare <ARTIFACT> <ARTIFACT>... --clusters <N> [--layers <L,L,...>]
ster vector project --model <MODEL> --pairs <PAIRS> --vector <VECTOR> --layer <L>
                    --strength <S> --components <N> [--revision <REVISION>]
                    [--device cpu] [--chat-template auto|off] [--precision f32|f16|bf16]
ster vector score --model <MODEL> --vector <VECTOR> --layer <L>
                  (--input <TEXT> | --input-file <FILE>) [--revision <REVISION>]
                  [--device cpu] [--chat-template auto|off] [--precision f32|f16|bf16]
ster vector ablate --model <MODEL> --vector <VECTOR> --strength <S> --output <DIR>
                   [--revision <REVISION>]
ster vector iti --model <MODEL> --pairs <PAIRS> --output <OUTPUT> --heads <N>
                --holdout <FRACTION> [--layers all] [--chat-template auto|off]
ster vector sae feature --model <MODEL> --sae <DIR|REPO> [--sae-path <FOLDER>]
                        --layer <L> --feature <F> --output <OUTPUT>
ster vector sae rank --model <MODEL> --sae <DIR|REPO> [--sae-path <FOLDER>]
                     --pairs <PAIRS> --layer <L> --top <N> [--chat-template auto|off]
ster generate --model <MODEL> (--prompt <PROMPT> | --prompts <SET> --output <FILE>)
              [--vector <VECTOR> --strength <S|L:S,L:S>]... [--system <FILE>]
              [--ablate <VECTOR>]... [--ablate-everywhere <VECTOR>]...
              [--steer-positions all|prompt|generated]
              [--condition <VECTOR> --condition-layer <L> --condition-threshold <T>
               [--condition-below]]
              [--adapter <ADAPTER>] [--revision <REVISION>] [--device cpu]
              [--chat-template auto|off] [--precision f32|f16|bf16|q8|q4]
              --max-new-tokens <N> --temperature <T>
              [--top-p <TOP_P>] [--top-k <K>] [--min-p <P>]
              [--repetition-penalty <R>] [--frequency-penalty <F>] [--presence-penalty <P>]
              [--stop <TEXT>]... [--batch-rows <N>] --seed <SEED>
              [--monitor <VECTOR> --monitor-layer <L>]
              [--json-schema <FILE> | --regex <PATTERN>] [--intervention <FILE>]
              [--cert-policy <POLICY> --cert-output <RECEIPT> [--weights <FILE|DIR>]
               [--spec-sha256 <HEX> --certificate-sha256 <HEX> [--proof-class <CLASS>]]]
ster vector export --model <MODEL> --vector <VECTOR> --format gguf --output <FILE>
ster vector import --model <MODEL> --input <FILE> --format gguf --trait-name <NAME> --output <VECTOR>
ster vector sweep --model <MODEL> --vector <VECTOR> --prompts <SET> --strengths <S,S,…>
                  [--layers <L,L,…>] --probe <VECTOR> --probe-layer <L>
                  --max-new-tokens <N> --temperature <T> [--top-p <P>] --seed <SEED>
                  [--batch-rows <N>] [--chat-template auto|off]
ster vector combine --term <VECTOR:WEIGHT>... [--orthogonal-to <VECTOR>]...
                    --trait-name <NAME> --output <VECTOR>
ster extract --model <MODEL> --input <INPUT> --output <OUTPUT>
             [--revision <REVISION>] [--device cpu] [--layers all]
             [--chat-template auto|off] [--precision f32|f16|bf16]
```

`--layers` takes `all`, a comma list, or a half-open range such as `8..16`,
exactly as it does under `ster tune`, and `--method` names the estimator
`vector train` fits: contrastive activation addition, the leading principal
direction, or a logistic probe. `--method random --seed <S>` fits nothing: it
is the control a fitted direction is measured against, one direction per
layer drawn from a standard normal stream seeded by `S` (layer after layer,
so one seed and one layer give one direction whichever other layers are
named) and normalized to unit length exactly as every fitted direction is,
so a strength means the same on it. It is written as a normal artifact
(`method: "random"`, the seed under `metadata.seed`) and scored on the pairs
like any other, so its `train_accuracy` is the chance level a fitted one has
to beat. `random` without `--seed`, and `--seed` with any other method, are
refused before anything is read (exit 2); `vector curve` and the request
bodies take no seed, so `random` is refused there. `--device` takes `cpu`,
`metal`, `cuda` (the first GPU) or `cuda:N` (the GPU at `N`, counted from 0
as the driver lists the devices this process sees), on every command that
loads a model. `--chat-template` and `--precision` are on
every one of these commands except `vector inspect` and `vector compare`,
which load no model. Each command prints a pretty JSON document on stdout,
and each is also an operation of `ster request`: `ster request vector/train`,
`vector/optimize`, `vector/curve`, `vector/evaluate`, `vector/inspect`, `vector/compare`, `vector/project`, `vector/score`, `vector/ablate`,
`generate` and `extract` read the request body as one JSON document on stdin,
where every flag above is a camelCase field, `chatTemplate` and `precision`
included, each defaulting to what the CLI defaults to, and print NDJSON log
events and one result event carrying the same document. The numbers have no
default on either side: `--holdout`, `--max-new-tokens`, `--temperature` and
`--seed` (and `holdout`, `maxNewTokens`, `temperature`, `seed`) are required,
and leaving one out is refused naming it. `--strength` scales the `--vector`
in the same place and exists only with one: every `--vector` needs its own,
and a strength without a vector is refused. The request carries the same
pairs as `steering: [{"vector": …, "strength": …}]`, each strength required.
`--top-p` is optional; without it generation samples the whole
distribution, and a temperature of zero is argmax. The process ends with
the operation; see [desktop requests](../desktop-requests.md).

Every command that reads hidden states counts what it read, so a run with
too few pairs or activations fails with the counts instead of writing a
quieter artifact. A pair set with no pairs is refused on load as
`pair set {path} contains no pairs` (and `pairs import --count N` over an
export that yields fewer is refused as `{source} yields {found} pairs, fewer
than --count N`); a prompt set with no prompts as `prompt set contains no
prompts`. Both are read before any weight, as are the holdout and `--sizes`
of `optimize` and `curve`, so a wrong one costs no checkpoint load. A
`--layers` selection that is not a number, a range of no layer or a layer
past the model is a usage refusal (exit 2) naming the segment at fault and
the model's layers. The decoder returns one hidden-size state at every
requested layer; a read that came back otherwise is a defect of the decoder
and stops the process. Fitting a direction refuses a read that is not finite
(a forward pass that overflowed at its `--precision`) naming the side, the
pair and the value, and two sides that read alike, which leave a direction
of no length; `extract` refuses a state that is not finite rather than write
it as `null`. Every refusal is declared on
[errors/workflow.md](../errors/workflow.md). `vector train`, `optimize`,
`curve`, `evaluate`, `project` and `extract` all read through the same
checks, and as `ster request` operations they end with the same refusal as
their error event.

Several `--vector`/`--strength` pairs steer several traits at once, as
wisent's `multi-steer` did: at every layer any of them carries, the sum of
each vector times its strength is added to the residual stream. A direction
and its negation at equal strengths cancel to the unsteered answer, and one
vector named twice at a strength steers as it does once at twice that
strength; every artifact passes the checks a single one does, and strengths
that are all zero are refused, since such a mix would steer nothing.

The same `--vector`/`--strength` pairs, read and checked the same way, steer
a multiple-choice read: `ster decide` answers a request and `ster decisions
benchmark` scores a labelled set with the sum added at every position the
model reads, so a direction's effect on accuracy is measured without
generating text ([decisions](../decisions.md#steered-decisions)).

`ster generate --prompts <SET> --output <FILE>` answers a whole prompt set
(`{"prompts": ["…"]}`, as [`docs/examples/prompts.json`](../examples/prompts.json)) with
the model loaded once and writes one `{"prompt", "model_output"}` per prompt, in the
set's order, to `--output`, then prints its path; every other flag means what it means
for one prompt. `--prompt` and `--prompts` exclude each other, `--output` goes with
`--prompts` only, and an empty set is refused with `prompt set contains no prompts`
before any weight is mapped. A steered sweep is one run per strength:

```bash
ster model fixture create --from docs/examples/model/fixture.json --output .build/prompt-fixture
ster generate --model .build/prompt-fixture --prompts docs/examples/prompts.json --output answers.json \
  --max-new-tokens 16 --temperature 0 --seed 7
```

## Composing steering

`--strength` takes one number for every layer the `--vector` beside it
carries, or `layer:strength` pairs (`8:4,9:2`) that scale each named layer on
its own and leave the artifact's other layers unsteered; a pair that names a
layer the artifact does not carry, or does not read, is refused before any
weight is read. `--ablate <VECTOR>` writes the artifact's direction out of
the residual stream at each layer it carries: the state's projection on it
is subtracted before any vector is added there, so a direction and its
negation are written out once. `--ablate-everywhere <VECTOR>` takes an
artifact of one layer and writes its direction out at every layer of the
model. Several ablated directions at one layer are made orthogonal first,
so each is removed once whatever order they are named in, and naming more
than one layer for `--ablate-everywhere` is refused.

`--steer-positions` chooses the passes the plan applies to: `all` (the
default), `prompt` (only the pass that reads the prompt's tokens) or
`generated` (only the passes after it, so the first sampled token is drawn
unsteered from the prompt's pass).

`--condition <VECTOR> --condition-layer <L> --condition-threshold <T>`
steers a prompt's answer only when the mean of the prompt's states at layer
`L` has a cosine similarity above `T` with the condition artifact's
direction there (`--condition-below`: at most `T`); it is read on each
prompt before the answer is sampled, said on the progress stream as
`condition at layer L: similarity S against threshold T, so the answer is
steered|unsteered`, and with `--prompts` recorded beside each answer as
`condition: {layer, similarity, threshold, below, holds}`. A threshold
outside -1 to 1 and a layer the condition artifact lacks are refused before
any weight is read. The request carries the same as `ablate`,
`ablateEverywhere`, `steerPositions`, `condition: {vector, layer, threshold,
below}` and `steering: [{"vector", "strength" | "layerStrengths"}]`.
`ster decide` and `ster decisions benchmark` take the same steering and
ablation flags, and `ster serve` takes them as its default steering
([serving](../start/serve.md)).

## Reading positions, estimators and their settings

`--position` chooses what each side's read keeps: `last` (the last token,
the default and what every artifact before it was fitted on), `mean` (the
mean over every token of the side) or `answer-mean` (the mean over the
tokens after the pair's `prompt`, which needs every pair to state one). The
artifact records it as `position`, and `vector evaluate` reads the pairs at
the position the artifact was fitted at. `vector optimize --positions`
ranks every listed position beside every layer and method.

`--method median` takes the per-dimension median of the positive reads
minus the median of the negative ones, robust to a few pairs that read far
from the rest. `--method lda` is Fisher's linear discriminant: the class
mean difference through the inverse of the pooled within-class covariance
plus `--lda-shrinkage` times the identity, solved by conjugate gradient.
`--lda-shrinkage` has no default and lda is refused without it. The other
estimators' settings are flags too, each with the constant it always had
as its default: `--pca-iterations` (64), `--logistic-steps` (300),
`--logistic-learning-rate` (0.1) and `--logistic-l2` (0.0001). A setting
outside its range (an iteration count of zero, a rate that is not a finite
number above zero) is refused before any weight is read, and every setting
the fitted method read is written to the artifact's `metadata`.

## Side effects of a strength

`vector evaluate --strengths` (and `vector optimize --strengths`, on the
held-out pairs, for the artifact it chose) measures how far each strength
moves the pairs. `--neutral <PROMPTS> --neutral-tokens <N>` also measures
what it does to text the pairs do not hold: each neutral prompt is
continued unsteered for `N` tokens, and each strength reports
`neutral_kl`, the mean per-token KL divergence of the steered model from
the unsteered one on those continuations, and `neutral_nll_delta`, how much
their negative log-likelihood rose. The two flags go together, and a set of
prompts the model ends before their first token is refused.

## Attention heads and autoencoder features

`ster vector iti` fits an inference-time intervention from the attention
heads ([ITI](methods/iti.md)), and `ster vector sae feature` and
`sae rank` take steering directions from a sparse autoencoder's features
([SAE features](methods/sae.md)). Both write ordinary steering artifacts.

## Interchange, sweeps, combinations and monitors

`ster vector export --format gguf` writes an artifact as a llama.cpp
control vector (`general.architecture` `controlvector`, a unit
`direction.{l+1}` per Ster layer `l`), which `llama-cli --control-vector`
reads; `ster vector import --format gguf` reads one back for a model,
normalizing each direction and keeping its length under
`metadata.direction_lengths`. `ster vector sweep` answers a prompt set at
every `--strengths` value (0 is the unsteered answer), with `--layers`
at each named layer alone, and scores each answer's tokens along a
`--probe` artifact as the steered model read them and by its negative
log-likelihood per token under the unsteered model: the trait moved
against what it cost. `ster vector combine` writes the weighted sum of
artifacts' unit directions at every layer, any `--orthogonal-to`
direction written out of it, made unit-length, each layer's length kept
under `metadata.combined_lengths`. `ster generate --monitor <VECTOR>
--monitor-layer <L>` answers each answer with its tokens' scores along the
artifact's direction at `L`, their least, greatest and mean; the
`generate` request takes `monitor: {vector, layer}`, and so does `ster
serve`.

`--json-schema` and `--regex` hold each answer to the compact JSON a
schema admits or the text a pattern matches whole, masking at every draw
the tokens that would leave it ([serving](../start/serve.md) describes the
same on the server). `--intervention` applies an edit `ster tune reft`
learned beside any steering.

## Selection, pair count, strength and inspection

How `ster vector optimize` publishes its ranking, how many pairs a direction
needs (`vector curve`), how far to steer (`vector evaluate --strengths`) and
what `vector inspect` prints are in [choosing a direction](choosing.md).

## Geometry and provenance

- [Comparison, projection, token scores and writing directions into weights](geometry.md)
  covers artifact geometry, a text scored token by token along a direction,
  result fields and useful refusals.
- [Provenance and chat-format transfer](provenance.md) covers native
  compatibility warnings and the published format-transfer measurement.

## Real qualification

[Steering qualification](qualification.md) documents the permanent
prompt-batch, mixture and pair/activation-count journeys, explicit artifact
and experiment inputs, meaningful refusals, retained evidence and GUI boundary.
