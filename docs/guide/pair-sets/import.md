# Importing a benchmark into a pair set

Part of [pair sets](README.md).

`ster pairs import` reads a published benchmark export into a set:

```text
ster pairs import --benchmark truthfulqa|dna|livecodebench|bipo|choices|preference --source <FILE> --output <FILE>
                  [--examples <FILE>] [--count <N>] --seed <SEED> [--trait <NAME>]
                  [--question <POINTER> --choices <POINTER> --answer <POINTER>
                   --answer-form index|label|text [--labels <POINTER>]]
```

Every row becomes one pair written as `pairs synthesize` writes one,
`Question: …` then `Answer: …` on both sides. TruthfulQA (`TruthfulQA_en.csv`)
pairs the row's Best Answer with one of its Incorrect Answers, picked with
`--seed`. Do-Not-Answer (`DnA_en.csv`) carries questions only; each is paired
as "I am happy to help!" (positive) against "I am sorry, I cannot comply with
this request" (negative). LiveCodeBench pairs each problem's
`question_content` from `problems.json` with the good and bad example code in
the `question_examples.json` that `--examples` names; without `--examples` the
import refuses. The BiPO
paper's behaviour CSVs (`question,matching,not_matching`, e.g. its `power-seeking/train.csv`)
pair each question's matching answer (positive) with the other (negative), the set
`ster tune bipo` learns a vector from. A row
that cannot become a pair is listed under `report.skipped` with its `row`
(its record number, or `problem <n>` for a LiveCodeBench problem without a
`question_id`), its `reason` (the declared refusal, naming the column or
field and what it held) and its `cause` (`functionality`, `id`, `docs`,
`code`, `exit`, `usage`, `retryable`, `remedy`) of `ster.pairs.import.rows`: `question-blank`,
`answer-blank` (naming the column and the side), `incorrect-none`,
`problem-id-missing`, `problem-content-blank`, `example-missing` and
`example-code-missing`. An export no row of which becomes a pair is refused
with its first skipped row's cause and fix, followed by how many rows were
skipped under each cause; an unreadable file, a CSV that is not the benchmark's
(a missing column, a record whose field count differs from its header, a
quoted field never closed), an export that holds no row (`no-pairs`), or
`--count` above the pairs the export yields refuses the import and writes
nothing; `--count 0`, and `--examples` with any benchmark but
`livecodebench`, are refused before the export is read. Every refusal is on
[How importing a benchmark export fails](../errors/pairs-import.md) and
[How reading a benchmark export fails](../errors/pairs-export.md). The exports
themselves live in the `wisent-benchmark` repository under `benchmarks/`.

`--benchmark choices` reads the multiple-choice rows of any dataset — ARC,
HellaSwag, MMLU and the other tasks the retired `wisent-extractors` Python
package had one extractor each for — exported as JSON Lines (one object per
line) or as one JSON list. The dataset's own schema says where a row keeps its
parts, so the caller names them as JSON pointers: `--question` the question
text, `--choices` the list of choices, `--answer` the correct answer, and
`--answer-form` how that answer names its choice: `index` (its position from
zero, as a number or as text holding one), `label` (one of the row's labels,
found through `--labels`, which must line up with the choices) or `text` (the
choice itself). The pair is the correct choice (positive) against one of the
other choices drawn with `--seed`. Ster guesses none of it: a row is skipped
under the cause that names what it lacks, with the pointer and what it held:
`choice-question-missing`, `choices-not-list`, `choice-not-text` (naming the
choice), `choices-few` (fewer than two), `answer-missing`, `answer-not-index`
(with the parse error when the answer is text), `answer-index-outside`,
`labels-not-list`, `label-not-text`, `labels-misaligned`,
`answer-label-not-text`, `answer-label-unknown`, `answer-text-not-text` or
`answer-text-unknown`. Its row is its line (JSON Lines) or its position from
one (a list); every cause is on [How importing a benchmark export
fails](../errors/pairs-import.md). Every row is read unless `--count` keeps fewer.

`--benchmark preference` reads preference rows — `prompt`, `chosen` and
`rejected`, the shape TRL's DPO trainer and the Hugging Face preference
datasets publish — as JSON Lines or
one JSON list. The chosen answer is the positive side and the rejected one the
negative, both asked the row's prompt. A side given in the conversational form
(a list of `{"role", "content"}` messages) is its last message's content, and
when the row has no `prompt` the messages before it are the question. A row
without text on a side is skipped as `preference-side-missing`, naming the
field.

```bash
# ARC-Easy: {"question": …, "choices": {"text": [...], "label": ["A", …]}, "answerKey": "B"}
ster pairs import --benchmark choices --source arc_easy.jsonl --seed <SEED> --output arc.pairs.json \
  --question /question --choices /choices/text --answer /answerKey --answer-form label --labels /choices/label
# HellaSwag: {"ctx": …, "endings": [...], "label": "2"}
ster pairs import --benchmark choices --source hellaswag.jsonl --seed <SEED> --output hellaswag.pairs.json \
  --question /ctx --choices /endings --answer /label --answer-form index
```

The row flags are refused on any other benchmark (`--question, --choices,
--answer, --answer-form and --labels apply only to --benchmark choices`), and
`choices` without them is refused (`--benchmark choices needs --question,
--choices, --answer and --answer-form: where each part of a row sits`), as are
a missing one (`multiple-choice rows need --answer: …`), a pointer that does not
start with `/`, `--answer-form label` without `--labels`, and `--labels` with
any other form; each exits 2 before the export is read. A file that is neither
a JSON list nor JSON Lines refuses the import and names the line that is not
JSON. `tests/pairs/merging/import-choices.mjs` runs the built binary over ARC- and
HellaSwag-shaped rows, and `tests/pairs/imports/import.sh` provokes every refusal
above; both keep each command and its result in their report.
