# Training a decision model

Part of [decisions](../decisions.md).

Four commands turn labelled decisions into a measured adapter, each reading
and writing the one labelled-decision document `ster calibrate` already reads:

- `ster decisions fetch` reads rows of a Hugging Face classification dataset
  into labelled decisions. Its configuration, split, text column and label
  column are named by the caller; none is assumed, because a guessed column
  trains on the wrong text in silence. A row whose text cell is null or blank, or whose
  label is not one of the column's class names, is skipped and counted under
  `skipped`; a text column a row lacks, a text cell that is not a string, a
  page without `rows`, or a label column without string class names is
  refused by name.

  A multiple-choice dataset, whose options differ from row to row (ARC,
  MMLU, TruthfulQA MC1, HellaSwag), is read instead of `--text-field` and
  `--label-field` with the row flags `ster pairs import --benchmark choices`
  takes, each a JSON pointer into the row and checked the same way before
  any row is asked for: `--question` (the state), `--choices` (the
  options), `--answer` and `--answer-form index|label|text`, with `--labels`
  for `label`:

  ```text
  ster decisions fetch --dataset allenai/ai2_arc --config ARC-Challenge --split test \
    --question /question --choices /choices/text --answer /answerKey \
    --answer-form label --labels /choices/label \
    --question-id answer --instructions "Which answer is correct?" --count 500 --output arc.json
  ```

  Each row becomes one choice question whose options are its choices (two
  of the same text are one option) and whose label is its correct choice.
  A row that cannot become one is listed under `report.refused` with its
  `row`, its `reason` and its `cause` of `ster.pairs.import.rows` (or
  `ster.decide.request.options-too-many` for more than 26 choices), and
  `label_counts` counts the position of the correct choice among the row's,
  from 0, so an answer key that favours one position is visible. A fetch
  whose every row is refused is refused with the first refused row's cause;
  a split with no row from `--offset` with `rows-none`. The two kinds of
  flags exclude each other (a usage error, exit 2).
- `ster decisions import` reads a JSONL file of `context`, `options` and
  `label` rows; the question's id and wording are the caller's. A line that
  cannot become a labelled decision is listed under `report.rejected` with
  its `line`, its `reason` (the declared refusal, with what the line held)
  and its `cause` of `ster.decisions.import.rows`: a line that is not JSON
  or not an object, a missing field, a context, options or label of another
  type, a blank context, fewer than two or more than 26 options, a blank or
  repeated option, or a label past the options. An export whose every line
  is refused is refused with its first refused line's cause and fix, and how
  many lines were refused under each cause.
- `ster decisions synthesize` writes labelled decisions with a hosted model
  through Stado's inference alternatives from a schema — a domain and the
  questions — one label per state by construction. `--per-option` and
  `--retry-multiplier` are required; `--temperature` and `--max-tokens` are
  sent when given, and without them the answering alternative's own apply;
  the report records the temperature and token budget stated (null for one
  left out).
- `ster decisions split` holds out a seeded fraction of examples, both
  `--holdout` and `--seed` stated by the caller; `ster tune decide` trains
  LoRA adapters on the training side; `ster decisions benchmark` measures the
  base model and the adapter on the held-out side over the stated
  `--ece-bins`.

`ster decisions benchmark` writes, beside its aggregate `metrics`,
`control` and `by_type`, one entry of `rows` per labelled question: the
`example` it belongs to (from 0), the `question` id, its `options` as a
label names them (a choice's option names, a score's levels, a noul's `true`
and `false`), the `gold` label, and a `base` read holding the `predicted`
option, whether it is `correct` and the `probabilities` of every option in
the order of `options`. With `--vector <ARTIFACT> --strength <S>` (repeated,
as `ster decide` takes them) every question is read a second time under the
steering artifacts: each row gains a `steered` read, and the report a
`steered` block with the `vectors` and strengths, its own `metrics` and
`by_type`, and how many questions the steering turned from wrong to right
(`improved`) and from right to wrong (`worsened`). One run therefore gives
base accuracy (`metrics.accuracy`), steered accuracy
(`steered.metrics.accuracy`) and both counts on the same rows; latency, input
tokens and the shuffled-state control are the unsteered read's.

```text
ster decisions benchmark --model <MODEL> --examples <HELD_OUT> --ece-bins <N> --output <REPORT>
                         [--adapter <ADAPTER>] [--calibration <CALIBRATION>]
                         [--chat-template auto|off] [--precision f32|f16|bf16]
                         [--permutations 0] [--device cpu|metal|cuda|cuda:N]
                         [--vector <ARTIFACT> --strength <S>]...
```

Each has its own page on the documentation site under CLI commands.
