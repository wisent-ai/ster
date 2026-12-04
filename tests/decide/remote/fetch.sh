#!/bin/sh
# Real test of the program's `decisions fetch` (`<program>.decisions.fetch`,
# docs/guide/errors/decide-pipeline.md) against the real Hugging Face datasets
# server, https://datasets-server.huggingface.co/rows, which is free and
# public: a classification set and a multiple-choice set fetched and the
# labelled decisions read back from the file, the refusals given before the
# server is asked (the count, and the multiple-choice row flags, checked as
# The program's `pairs import --benchmark choices` checks them,
# `<program>.pairs.import.fields`), and the refusals of what the server really
# answers for real public datasets: a dataset it does not hold, a dataset
# whose viewer it fails to serve, label and text columns of the wrong kind,
# class names of the wrong kind or number, labels the classes do not name,
# and an offset past the split's end. Every refused fetch writes no file.
#
# Usage: tests/decide/remote/fetch.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=fetch . "$(dirname "$0")/../harness.sh"

ROWS=https://datasets-server.huggingface.co/rows
ARC="--dataset allenai/ai2_arc --config ARC-Challenge --split test"
IMDB="--dataset stanfordnlp/imdb --config plain_text --split train"
SENTIMENT="--question-id sentiment --instructions kindness --output $ROOT/fetched.json"

unfetched() { [ ! -e "$ROOT/fetched.json" ] || fail "a refused fetch wrote $ROOT/fetched.json"; }

# The first four rows of GLUE SST-2's validation split, as the server serves
# them: their sentences and labels 1, 0, 1, 1 of the classes negative and
# positive.
a_classification_set_is_fetched() {
  run 0 decisions fetch --dataset nyu-mll/glue --config sst2 --split validation --text-field sentence \
    --label-field label $SENTIMENT --count 4
  printf '%s' "$out" | jq -e --arg path "$ROOT/fetched.json" '. == {path: $path, report: {
    dataset: "nyu-mll/glue", config: "sst2", split: "validation", options: ["negative", "positive"],
    requested: 4, rows: 4, examples: 4, skipped: 0, label_counts: {negative: 1, positive: 3}}}' >/dev/null \
    || fail "the fetch does not report the four rows it read: $out"
  jq -e '.examples == ([
      ["it '"'"'s a charming and often affecting journey .", "positive"],
      ["unflinchingly bleak and desperate", "negative"],
      ["allows us to hope that nolan is poised to embark a major career as a commercial yet inventive filmmaker .", "positive"],
      ["the acting , costumes , music , cinematography and sound are all astounding given the production '"'"'s austere locales .", "positive"]
    ] | map({state: .[0], answers: {sentiment: .[1]}, questions: {sentiment: {type: "choice",
      instructions: "kindness", criteria: {negative: null, positive: null}}}}))' "$ROOT/fetched.json" >/dev/null \
    || fail "the written decisions are not the four rows labelled with their classes: $(cat "$ROOT/fetched.json")"
  rm "$ROOT/fetched.json"
  passed a_classification_set_is_fetched
}

# ARC-Challenge's first two test rows: each row's own choices are its
# options, and its answer key names the third and the second of them.
a_multiple_choice_set_is_fetched() {
  run 0 decisions fetch $ARC --question /question --choices /choices/text --answer /answerKey \
    --answer-form label --labels /choices/label --question-id answer --instructions "which answer is right ?" --count 2 \
    --output "$ROOT/fetched.json"
  printf '%s' "$out" | jq -e --arg path "$ROOT/fetched.json" '. == {path: $path, report: {
    dataset: "allenai/ai2_arc", config: "ARC-Challenge", split: "test", requested: 2, rows: 2,
    examples: 2, skipped: 0, label_counts: {"1": 1, "2": 1}}}' >/dev/null \
    || fail "the fetch does not report the two rows it read: $out"
  jq -e '.examples == ([
      ["An astronomer observes that a planet rotates faster after a meteorite impact. Which is the most likely effect of this increase in rotation?",
        ["Planetary density will decrease.", "Planetary years will become longer.", "Planetary days will become shorter.", "Planetary gravity will become stronger."], 2],
      ["A group of engineers wanted to know how different building designs would respond during an earthquake. They made several models of buildings and tested each for its ability to withstand earthquake conditions. Which will most likely result from testing different building designs?",
        ["buildings will be built faster", "buildings will be made safer", "building designs will look nicer", "building materials will be cheaper"], 1]
    ] | map({state: .[0], answers: {answer: .[1][.[2]]}, questions: {answer: {type: "choice",
      instructions: "which answer is right ?", criteria: (.[1] | map({key: ., value: null}) | from_entries)}}}))' \
    "$ROOT/fetched.json" >/dev/null \
    || fail "the written decisions are not the two questions with their own choices: $(cat "$ROOT/fetched.json")"
  rm "$ROOT/fetched.json"
  passed a_multiple_choice_set_is_fetched
}

a_count_of_zero_is_refused() {
  run 2 decisions fetch $IMDB --text-field text --label-field label $SENTIMENT --count 0
  said "Error: checking the fetch settings: --count 0 asks for no row, so no labelled decision could be written; observed: --count 0; fix: leave --count out to read every row of the split from --offset"
  unfetched
  passed a_count_of_zero_is_refused
}

# A pointer without its slash is refused before any row is asked for.
a_choice_pointer_without_its_slash_is_refused() {
  run 2 decisions fetch $ARC --question question --choices /choices/text --answer /answerKey \
    --answer-form label --labels /choices/label --question-id answer --instructions "which answer is right ?" --count 4 \
    --output "$ROOT/fetched.json"
  said "Error: reading the row flags of \`$OWN_PROGRAM decisions fetch\`: --question \"question\" is not a JSON pointer, which starts with / (for example /question or /choices/text); observed: --question \"question\"; fix: write --question as a JSON pointer (RFC 6901) from the row's root, e.g. /question"
  unfetched
  passed a_choice_pointer_without_its_slash_is_refused
}

a_missing_choice_flag_is_refused() {
  run 2 decisions fetch $ARC --question /question --choices /choices/text --answer /answerKey \
    --question-id answer --instructions "which answer is right ?" --count 4 --output "$ROOT/fetched.json"
  said "Error: reading the row flags of \`$OWN_PROGRAM decisions fetch\`: multiple-choice rows need --answer-form: --question, --choices, --answer and --answer-form name where each part of a row sits; observed: given: --question /question, --choices /choices/text, --answer /answerKey; fix: add --answer-form: a JSON pointer to that part of a row, or for --answer-form the form the answer takes (index, label or text)"
  unfetched
  passed a_missing_choice_flag_is_refused
}

# The command line reader (wisent-args, src/parse/validate.rs and src/error.rs) refuses the
# class-label columns beside the multiple-choice flags with its own ArgumentConflict
# sentence, the first argument given, --text-field, against the one that conflicts, then
# the command's usage, which that reader renders from the declared flags (the hole).
class_and_choice_flags_together_are_refused() {
  run 2 decisions fetch $ARC --text-field question --label-field answerKey --choices /choices/text \
    --question-id answer --instructions "which answer is right ?" --count 4 --output "$ROOT/fetched.json"
  said "error: the argument '--text-field <TEXT_FIELD>' cannot be used with '--choices <CHOICES>'

Usage: $OWN_PROGRAM decisions fetch " "

For more information, try '--help'."
  unfetched
  passed class_and_choice_flags_together_are_refused
}

# The server answers a dataset the Hub does not hold with 401 and its words.
an_unknown_dataset_is_refused() {
  run 1 decisions fetch --dataset example-owner/juniper-vale --config default --split train --text-field text \
    --label-field label $SENTIMENT --count 4
  said "Error: asking the datasets server for rows of example-owner/juniper-vale: the datasets server answered 401: it serves no rows of example-owner/juniper-vale with config default and split train to this account (a dataset, config or split it does not hold, or a gated one); observed: GET $ROWS?dataset=example-owner/juniper-vale&config=default&split=train&offset=0&length=4 answered HTTP 401; the server said: The dataset does not exist, or is not accessible without authentication (private or gated). Please check the spelling of the dataset name or retry with authentication.; fix: name a dataset, --config and --split https://huggingface.co/datasets/example-owner/juniper-vale lists, or one this account may read"
  unfetched
  passed an_unknown_dataset_is_refused
}

# Hugging Face's own documentation build set turns its viewer off
# (`viewer: false` on its card), and the server answers its rows with 500.
a_datasets_server_failing_on_its_side_is_refused() {
  run 69 decisions fetch --dataset hf-doc-build/doc-build --config default --split train --text-field text \
    --label-field label $SENTIMENT --count 1
  said "Error: asking the datasets server for rows of hf-doc-build/doc-build: the datasets server answered 500: it failed on its side and served no rows of hf-doc-build/doc-build: a fault of the server, or a dataset whose viewer is off, whose rows it never serves; observed: GET $ROWS?dataset=hf-doc-build/doc-build&config=default&split=train&offset=0&length=1 answered HTTP 500; the server said: Unexpected error.; fix: run the command again once https://status.huggingface.co shows the datasets server serving; when it repeats while other datasets are served, https://huggingface.co/datasets/hf-doc-build/doc-build says whether its viewer is off"
  unfetched
  passed a_datasets_server_failing_on_its_side_is_refused
}

# IMDB's columns are text, a string, and label, a ClassLabel of neg and pos.
a_label_column_the_dataset_lacks_is_refused() {
  run 1 decisions fetch $IMDB --text-field text --label-field sentiment $SENTIMENT --count 1
  said "Error: reading the label column 'sentiment' of stanfordnlp/imdb: the dataset has no column named 'sentiment'; observed: the dataset's columns: text, label; fix: name one of the dataset's class-label columns with --label-field"
  unfetched
  passed a_label_column_the_dataset_lacks_is_refused
}

a_label_column_that_is_not_a_class_label_is_refused() {
  run 1 decisions fetch $IMDB --text-field text --label-field text $SENTIMENT --count 1
  said "Error: reading the label column 'text' of stanfordnlp/imdb: column 'text' is no class label with named classes, so its values name no option; observed: column 'text' is {\"_type\":\"Value\",\"dtype\":\"string\"}; fix: name a ClassLabel column with --label-field; the dataset's columns are listed on https://huggingface.co/datasets/stanfordnlp/imdb"
  unfetched
  passed a_label_column_that_is_not_a_class_label_is_refused
}

# The server names medical_questions_pairs' two classes by the numbers 0 and 1.
a_class_named_with_no_text_is_refused() {
  run 1 decisions fetch --dataset curaihealth/medical_questions_pairs --config default --split train \
    --text-field question_1 --label-field label $SENTIMENT --count 1
  said "Error: reading the class names of column 'label' of curaihealth/medical_questions_pairs: column 'label' names a class with something other than text, and an option is named by text; observed: class 0: 0; fix: name another class-label column with --label-field, or a --dataset whose class names are text"
  unfetched
  passed a_class_named_with_no_text_is_refused
}

# Every plant of plantNaturalist500k is of the kingdom Plantae, its one class.
a_label_column_with_one_class_is_refused() {
  run 1 decisions fetch --dataset anhaltai/plantNaturalist500k --config default --split train \
    --text-field gbifID --label-field kingdom $SENTIMENT --count 1
  said "Error: reading the class names of column 'kingdom' of anhaltai/plantNaturalist500k: column 'kingdom' names 1 class(es), and a choice needs at least two options; observed: classes: Plantae; fix: name a class-label column with two or more classes with --label-field"
  unfetched
  passed a_label_column_with_one_class_is_refused
}

# BANKING77 names 77 intents, and a choice is answered under A to Z.
a_label_column_with_too_many_classes_is_refused() {
  run 1 decisions fetch --dataset PolyAI/banking77 --config default --split train --text-field text \
    --label-field label $SENTIMENT --count 1
  said "Error: reading the class names of column 'label' of PolyAI/banking77: column 'label' names 77 classes, and a choice is answered under one of 26 letters; observed: classes: 77; the most: 26; fix: name a class-label column with at most 26 classes with --label-field"
  unfetched
  passed a_label_column_with_too_many_classes_is_refused
}

a_text_column_the_dataset_lacks_is_refused() {
  run 1 decisions fetch $IMDB --text-field review --label-field label $SENTIMENT --count 1
  said "Error: reading row 0 of stanfordnlp/imdb: the row has no column 'review', so it carries no text to decide about; observed: the row's columns: label, text; fix: name one of the dataset's text columns with --text-field"
  unfetched
  passed a_text_column_the_dataset_lacks_is_refused
}

# IMDB's first training row is labelled 0, neg.
a_text_column_that_holds_no_text_is_refused() {
  run 1 decisions fetch $IMDB --text-field label --label-field label $SENTIMENT --count 1
  said "Error: reading row 0 of stanfordnlp/imdb: column 'label' holds 0 in this row, not text; observed: row 0: label: 0; fix: name a column that holds text with --text-field"
  unfetched
  passed a_text_column_that_holds_no_text_is_refused
}

# GLUE withholds its test labels: every SST-2 test row is labelled -1.
rows_without_a_known_label_are_refused() {
  run 1 decisions fetch --dataset nyu-mll/glue --config sst2 --split test --text-field sentence \
    --label-field label $SENTIMENT --count 4
  said "Error: turning rows 0..4 of nyu-mll/glue into labelled decisions: no row read carried both a text and a label the dataset's classes name; observed: rows read: 4; skipped: 4; classes: negative, positive; fix: fetch from another --offset or --split, or name the columns that hold the text and the label"
  unfetched
  passed rows_without_a_known_label_are_refused
}

# ARC-Challenge's test split holds 1172 rows, 0 to 1171.
a_split_without_rows_from_the_offset_is_refused() {
  run 1 decisions fetch $ARC --question /question --choices /choices/text --answer /answerKey \
    --answer-form label --labels /choices/label --question-id answer --instructions "which answer is right ?" --count 4 \
    --offset 1172 --output "$ROOT/fetched.json"
  said "Error: reading rows from 1172 of allenai/ai2_arc: the split test holds no row from offset 1172, so there is no multiple-choice row to turn into a labelled decision; observed: rows read: 0; --split test; --offset 1172; fix: fetch from a lower --offset, or name a --split that holds rows"
  unfetched
  passed a_split_without_rows_from_the_offset_is_refused
}

a_classification_set_is_fetched
a_multiple_choice_set_is_fetched
a_count_of_zero_is_refused
a_choice_pointer_without_its_slash_is_refused
a_missing_choice_flag_is_refused
class_and_choice_flags_together_are_refused
an_unknown_dataset_is_refused
a_datasets_server_failing_on_its_side_is_refused
a_label_column_the_dataset_lacks_is_refused
a_label_column_that_is_not_a_class_label_is_refused
a_class_named_with_no_text_is_refused
a_label_column_with_one_class_is_refused
a_label_column_with_too_many_classes_is_refused
a_text_column_the_dataset_lacks_is_refused
a_text_column_that_holds_no_text_is_refused
rows_without_a_known_label_are_refused
a_split_without_rows_from_the_offset_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
