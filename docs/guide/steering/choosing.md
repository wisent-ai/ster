# Choosing a direction: selection, pair count, strength and inspection

Part of [steering](README.md).

## Selection

`ster vector optimize` fits every layer-and-method combination on part of the pair
set, ranks the candidates on pairs none of them were fitted on, and writes the
winner. What is new is that it publishes the ranking. It used to print the
choice — layer 9, method pca — which is a result with no evidence attached, and
a chooser that publishes only its choice is asking to be trusted.

The document is the artifact summary plus a `selection` object holding
`holdout`, with `fraction`, `fit_pairs` and `holdout_pairs`, and `candidates`, one row per
layer and method carrying `layer`, `method`, `holdout_accuracy`,
`holdout_margin`, `holdout_effect_size` and `selected`. Exactly one row has
`selected` true. The rows
stay in the order the search walked them rather than sorted by score, so two
runs over the same layers diff line for line. The scores cost nothing to carry:
they were computed to make the decision.

`holdout_effect_size` is Cohen's d of the held-out sides along the
candidate's direction: the mean positive projection minus the mean negative
one, over their spread pooled around each side's own mean, `null` when the
projections do not spread at all. It is the answer wisent's
`check-linearity` gave — whether a trait lies along a line at a layer — as a
number at every layer and method instead of a LINEAR or WEAKLY_LINEAR label
cut at thresholds nobody stated; the caller reads it against whatever bar
their use needs.

The split is the caller's: `--holdout` is the fraction of the pairs held out,
rounded to whole pairs, and what decides whether the ranking means anything is
the two counts it produced. The run says them before it starts —
`fitting each candidate on 3 pairs and ranking on a 1-pair holdout` — and when
the holdout comes out at a single pair it says what that costs:

```text
a one-pair holdout scores every candidate 0 or 1, so this ranking separates almost nothing; add pairs to make the choice mean something
```

That is a fact about the input rather than a defect, so it is stated rather
than refused. A fraction that leaves either side without a pair is refused
before any activation is read:
`a held-out fraction of 0.1 over 4 contrastive pairs leaves 4 pairs to fit and 0 to rank on; both need at least one`.
A fraction outside (0, 1) is refused as
`the held-out fraction must be above zero and below one; got 1.5` for `--holdout 1.5`. Ranking prefers accuracy and breaks ties on margin,
so on a holdout of one pair the tiebreak is doing all of the work.

The published direction is then refitted on every pair, holdout included, and
the artifact's `metadata` records that in one sentence:
`chosen over 66 candidates on a 1-pair holdout, then refitted on all 4 pairs`.
The split existed to rank candidates, and once the ranking is done, throwing
away the held-out evidence would be paying for the measurement twice. It also
means the `train_accuracy` and `train_margin` the artifact carries are the
refit's numbers over the whole set rather than the holdout scores in the table:
the table is the evidence for the choice, and the artifact's own numbers
describe the direction that was written.

## Pair count

`ster vector curve` answers how many pairs a direction needs, the question
wisent's `optimize-sample-size` asked. The last `--holdout` fraction of the
set is held out exactly as `vector optimize` holds it out; `--method` is then
fitted at every layer on the first `N` pairs of the rest for every `N` in
`--sizes`, and every fit is scored on the same held-out pairs. The answer
lists one point per size and layer (`size`, `layer`, `holdout_accuracy`,
`holdout_margin`, `holdout_effect_size`), the `holdout` it was cut with, and per layer under
`enough` the smallest size that reached the best held-out accuracy any size
reached there. Ster states no size, method or fraction. A size larger than
the pairs left to fit on is refused as
`a size of <N> pairs does not fit in the <FIT> pairs left to fit on after holding out <HELD>`,
and the fraction is refused exactly as `vector optimize` refuses it.

wisent's `optimize-classification` ranked probes per layer; `vector optimize`
ranks the logistic probe beside caa and pca at every layer on the same
holdout. Its `optimize` ran every search at once; here that is `vector
optimize` and `vector curve` run one after the other. Its
`optimization-cache` kept those runs' results; here each run's result is the
artifact or report it writes.

wisent's analysis commands are these primitives composed. Its
`cluster-benchmarks` grouped benchmarks by how alike their directions are:
fit one artifact per benchmark's pairs with `vector train` and group them
with `vector compare --clusters`. Its `geometry-search` looked for one
direction good across benchmarks: `pairs merge` the benchmarks' sets and
`vector optimize` the result, whose holdout spans all of them. Its `zwiad`
report — layer sensitivity, method comparison, similarity between traits —
is `vector optimize`'s table (every layer and method on one holdout), `vector
compare` between traits, and `vector project` for the picture of one.

## Strength

A direction says which way to move the residual stream; how far is a separate
question, and `ster generate` refuses to guess it. `ster vector evaluate --strengths`
answers it on pairs. Each strength named is added with the artifact to the
frozen model, and every pair is scored twice: the steered model's
log-probability of each side minus the unsteered model's. A pair is ordered
when steering raised its positive side more than its negative side, and its
shift is the difference. A strength that pushes too hard drags both sides down
together and orders fewer pairs — the over-steering a representation score
cannot see.

```bash
ster model fixture create --from docs/examples/model/fixture.json --output .build/strength-fixture
ster vector train --model .build/strength-fixture --pairs docs/examples/pairs.json --output calm.ster.json --layers 2
ster vector evaluate --model .build/strength-fixture --pairs docs/examples/pairs.json --vector calm.ster.json \
  --strengths -1,0.5,1,2,4 --batch-size 4 --max-sequence 256
```

The report gains a `strength` object: `method`, `layers`, `pairs`,
`scored_pairs`, `skipped_long`, `selected_strength`, and `candidates`, one row
per strength in the order given, carrying `strength`, `ordered` (the share of
scored pairs ordered), `mean_shift` and `selected`. The choice follows
`optimize`'s rule: the largest share ordered, the larger mean shift breaking a
tie. Score it on pairs the artifact was not fitted on when the choice has to
mean something beyond them.

Ster names no strength, batch or sequence limit. `--batch-size` (pairs per
forward pass) and `--max-sequence` (the longest side measured, in tokens) are
required with `--strengths` and refused without it; a pair longer than the
limit is skipped, counted in `skipped_long` and named on the progress stream.
The refusals: `--strengths needs --batch-size; Ster assumes none`,
`--strengths needs --max-sequence; Ster assumes none`,
`strength selection needs finite strengths, not inf`,
`strength selection requires batch size of at least one`, and the artifact
checks generation makes (another model, another width, a layer the model
lacks). Through `ster request vector/evaluate` the fields are `strengths`,
`batchSize` and `maxSequence`, with the same requirements.

## Inspection

`ster vector inspect` validates an artifact and prints a summary of it. It used to
serialize the artifact itself, which on a twenty-two-layer 2048-wide checkpoint
is forty-five thousand floats down a terminal, while `ster tune inspect` beside
it printed tensor names and shapes. A steering vector's content is not readable
and its shape and length are, so `inspect` now prints the same document `train`
and `optimize` print: `schema_version`, `product`, `model`, `model_revision`,
`trait_name`, `method`, `hidden_size`, `precision`, `chat_template`,
`metadata`, and a `layers` array carrying, per layer, `layer`, `width`, `norm`,
`train_accuracy` and `train_margin`. Nothing was removed from the artifact; the
numbers are still on disk for anything that wants them.

`norm` is the Euclidean length of the direction, accumulated in `f64` because a
two-thousand-term sum of squares in `f32` loses its low bits. Every direction
Ster writes is unit-normalized, so a norm that is not 1.0 to within rounding is
the fastest available sign that a file was written by something other than
Ster.
