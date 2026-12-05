#!/bin/sh
# Real test of how reading labelled examples fails (`<program>.decide.examples`)
# through the built binary: `<program> calibrate` on the lettered fixture
# tests/decide/harness.sh writes, given a missing, unreadable or broken
# example set, or one whose labels break a rule. Every refusal is made before
# the checkpoint loads, and no calibration is written.
#
# Usage: tests/decide/examples.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=examples . "$(dirname "$0")/harness.sh"

jq '{examples: [(. + {answers: {weather: "calm"}})]}' "$ROOT/ok.json" >"$ROOT/examples.json"
# The labelled example set's form, as the refusal of a file that is not one names it
# (EXAMPLES_FORM, src/failures/decide/calibration.rs).
FORM="{\"examples\": [{\"request\": <decision request>, \"answers\": {\"<question id>\": <the option it names>}}]}, as \`$OWN_PROGRAM decisions import\` and \`$OWN_PROGRAM decisions synthesize\` write it"
# examples NAME JQ: a copy of examples.json through JQ, its path in $EXAMPLES.
examples() {
  EXAMPLES="$ROOT/$1.json"
  jq "$2" "$ROOT/examples.json" >"$EXAMPLES"
}
calibrate() {
  run 1 calibrate --model "$MODEL" --chat-template off --examples "$1" --ece-bins 10 \
    --output "$ROOT/never.json"
  [ ! -e "$ROOT/never.json" ] || fail "a calibration was written from $1"
}

a_missing_example_set_is_refused() {
  calibrate "$ROOT/absent.json"
  said "Error: reading labelled examples $ROOT/absent.json: no file is there: nothing at $ROOT/absent.json is the labelled example set named; observed: path: $ROOT/absent.json (absent); its directory $ROOT; the system answered: " \
    "; fix: name an existing labelled example set with --examples (\`ls -ln $ROOT\` shows what that directory holds), or write one with \`$OWN_PROGRAM decisions import\` or \`$OWN_PROGRAM decisions synthesize\`"
  passed a_missing_example_set_is_refused
}

a_directory_named_as_the_examples_is_refused() {
  calibrate "$ROOT/spec"
  said "Error: reading the labelled example set $ROOT/spec: $ROOT/spec is a directory, and the labelled example set is one file; observed: path: $ROOT/spec (a directory, " \
    " bytes, mode " ", owner uid $ME); error kind " "; the system answered: " \
    "; fix: name the file that holds the labelled example set, not a directory; \`ls -ln $ROOT/spec\` shows what the directory holds"
  passed a_directory_named_as_the_examples_is_refused
}

an_example_set_that_is_not_json_is_refused() {
  printf '[' >"$ROOT/broken.json"
  calibrate "$ROOT/broken.json"
  said "Error: reading the labelled example set $ROOT/broken.json: it ends before its JSON value closes: it was cut short while it was written (a full disk, a process stopped midway); observed: path: $ROOT/broken.json (a file, 1 bytes, mode " \
    ", owner uid $ME); the JSON reader ran out at line " ", column " ": " \
    "; fix: write the labelled example set again; it is $FORM"
  passed an_example_set_that_is_not_json_is_refused
}

an_empty_example_set_is_refused() {
  examples none '.examples = []'
  calibrate "$EXAMPLES"
  said "Error: checking the labelled examples: the set holds no example, and a temperature is fitted on labelled examples; observed: $EXAMPLES (a file, $(wc -c <"$EXAMPLES" | tr -d ' ') bytes, mode " \
    ", owner uid $ME): \"examples\": []; fix: add at least one example with a request and the answer a person gave to one of its questions"
  passed an_empty_example_set_is_refused
}

a_label_for_a_question_not_asked_is_refused() {
  examples unasked '.examples[0].answers = {sky: "clear"}'
  calibrate "$EXAMPLES"
  said "Error: checking labelled example 0: it labels question 'sky', which its request does not ask; observed: questions asked: loud, weather; fix: label one of the questions its request asks, or add question 'sky' to the request"
  passed a_label_for_a_question_not_asked_is_refused
}

a_label_that_is_not_an_option_is_refused() {
  examples stranger '.examples[0].answers = {weather: "fog"}'
  calibrate "$EXAMPLES"
  said "Error: checking labelled example 0: it answers question 'weather' with \"fog\", which is not one of its options; observed: answer: \"fog\"; options: \"calm\", \"storm\"; fix: answer a choice question with one of its option names, a score question with a level index from 0, and a noul question with true or false"
  passed a_label_that_is_not_an_option_is_refused
}

an_example_set_without_labels_is_refused() {
  examples unlabelled '.examples[0].answers = {}'
  calibrate "$EXAMPLES"
  said "Error: checking the labelled examples: none of its 1 examples labels a question, so there is nothing to fit on; observed: examples: 1; labelled questions: 0; fix: give at least one example an answers entry naming the option a person chose"
  passed an_example_set_without_labels_is_refused
}

a_missing_example_set_is_refused
a_directory_named_as_the_examples_is_refused
an_example_set_that_is_not_json_is_refused
an_empty_example_set_is_refused
a_label_for_a_question_not_asked_is_refused
a_label_that_is_not_an_option_is_refused
an_example_set_without_labels_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
