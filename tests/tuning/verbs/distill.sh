#!/bin/sh
# Real test of the program's `tune distill` on the four-layer fixture: the teacher,
# the fixture steered by a vector the program's `vector train` writes from
# docs/examples/pairs.json, answers every prompt of
# docs/examples/tuning/examples.json exactly as the program's `generate --prompts`
# answers it under the same steering, those answers are the distilled set
# written to --distilled, and the adapters are trained on that set with the
# steering recorded in their sidecar. Its refusals: a teacher that is not
# steered, a distilled set written over its source, and an example the
# teacher cannot be asked.
#
# Usage: tests/tuning/verbs/distill.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=distill
. "$(dirname "$0")/../harness.sh"

VECTOR="$ROOT/calm.json"
run 0 vector train --model "$MODEL" --pairs "$ROOT/pairs.json" --output "$VECTOR" --layers 1
TEACHER="--max-new-tokens 6 --temperature 0"
FAILED="Error: distilling a steered model into adapters"

a_steered_teachers_answers_are_what_the_adapters_train_on() {
  distilled="$ROOT/distill/distilled.json"
  adapter="$ROOT/distill/adapter.safetensors"
  # shellcheck disable=SC2086
  tune 0 distill "$SFT" --output "$adapter" --distilled "$distilled" --vector "$VECTOR" --strength 8 $TEACHER
  [ "$(printf '%s' "$out" | jq -r .path)" = "$adapter" ] || fail "the run reported another path than $adapter: $out"
  jq '{prompts: [.examples[].prompt]}' "$ROOT/examples.json" >"$ROOT/distill-prompts.json"
  # shellcheck disable=SC2086
  run 0 generate --model "$MODEL" --prompts "$ROOT/distill-prompts.json" --output "$ROOT/steered.json" \
    --vector "$VECTOR" --strength 8 --seed 1 $TEACHER
  expected=$(jq -c '{examples: [.[] | {prompt, completion: .model_output}]}' "$ROOT/steered.json")
  found=$(jq -c '{examples}' "$distilled")
  [ "$found" = "$expected" ] \
    || fail "the distilled set is not the steered model's answers to the examples' prompts: $found, expected $expected"
  sidecar="${adapter%.safetensors}.json"
  jq -e --arg examples "$ROOT/examples.json" --arg distilled "$distilled" --arg vector "$VECTOR" \
    '.train.distill == {examples: $examples, distilled: $distilled, vectors: [$vector], strengths: ["8"],
    ablated: [], max_new_tokens: 6, temperature: 0, top_p: null}' "$sidecar" >/dev/null \
    || fail "the sidecar does not record the steering the examples were answered under: $(jq -c .train.distill "$sidecar")"
  [ "$(jq -cS .train "$sidecar")" = "$(printf '%s' "$out" | jq -cS .report)" ] \
    || fail "the sidecar's train record is not the report the run printed: $out"
  passed a_steered_teachers_answers_are_what_the_adapters_train_on
}

a_batched_teacher_answers_as_one_at_a_time() {
  # shellcheck disable=SC2086
  tune 0 distill "$SFT" --output "$ROOT/batched/adapter.safetensors" --distilled "$ROOT/batched/distilled.json" \
    --vector "$VECTOR" --strength 8 --batch-rows 3 $TEACHER
  cmp -s "$ROOT/batched/distilled.json" "$ROOT/distill/distilled.json" \
    || fail "the teacher answering three at a time wrote $(cat "$ROOT/batched/distilled.json") where one at a time it wrote $(cat "$ROOT/distill/distilled.json")"
  passed a_batched_teacher_answers_as_one_at_a_time
}

distilling_without_a_vector_is_refused() {
  # shellcheck disable=SC2086
  tune 2 distill "$SFT" --distilled "$ROOT/unsteered/distilled.json" $TEACHER
  said "$FAILED: distillation needs a teacher that differs from the student, and without a --vector the teacher is the base model itself, whose answers the adapters would learn to give unchanged; observed: --vector given 0 times; fix: give the steering the adapters learn to reproduce, as --vector with its --strength, such as --vector honesty.json --strength 4"
  [ -e "$ROOT/unsteered/distilled.json" ] && fail "a refused run wrote a distilled set"
  passed distilling_without_a_vector_is_refused
}

writing_the_distilled_examples_over_their_source_is_refused() {
  # shellcheck disable=SC2086
  tune 2 distill "$SFT" --distilled "$ROOT/examples.json" --vector "$VECTOR" --strength 8 $TEACHER
  said "$FAILED: the distilled examples would be written over the examples they are distilled from, which would lose the source's own completions; observed: --examples $ROOT/examples.json and --distilled $ROOT/examples.json; fix: give --distilled a path of its own, such as distilled.json beside the examples"
  passed writing_the_distilled_examples_over_their_source_is_refused
}

an_example_of_a_conversation_is_refused() {
  jq -n '{examples: [{prompt: "question : describe the sea .", completion: "answer : calm ."},
    {messages: [{role: "user", content: "describe the sea ."}, {role: "assistant", content: "calm ."}]}]}' \
    >"$ROOT/conversation.json"
  # shellcheck disable=SC2086
  tune 1 distill "$SFT" --examples "$ROOT/conversation.json" --distilled "$ROOT/conversation/distilled.json" \
    --vector "$VECTOR" --strength 8 $TEACHER
  said "$FAILED: the steered teacher answers each example's prompt, under its system turn when it has one, and example 1 is a conversation of several turns, which the teacher cannot be asked; observed: example 1 of 2: a conversation of several turns; fix: distill from examples of a prompt and a completion without images, or train these examples with $OWN_PROGRAM tune sft"
  passed an_example_of_a_conversation_is_refused
}

a_steered_teachers_answers_are_what_the_adapters_train_on
a_batched_teacher_answers_as_one_at_a_time
distilling_without_a_vector_is_refused
writing_the_distilled_examples_over_their_source_is_refused
an_example_of_a_conversation_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
