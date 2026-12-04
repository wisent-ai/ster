#!/bin/sh
# Real test of how choosing the strength a steering artifact is added at
# fails (`<program>.tune.strength`), through `<program> vector evaluate --strengths`.
# Every refusal exits 2 before the model, the artifact or the pairs are
# read: the runs name a model and an artifact that do not exist, so a
# refusal that came after either was looked for would say so instead.
#
# Usage: tests/tuning/scales/strength.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=strength
. "$(dirname "$0")/../harness.sh"

EVALUATE="--model $ROOT/no-such-model --vector $ROOT/no-such-vector.json --pairs $ROOT/pairs.json"

a_strength_that_is_not_finite_is_refused() {
  # shellcheck disable=SC2086
  run 2 vector evaluate $EVALUATE --strengths 1,inf --batch-size 1 --max-sequence 64
  said "Error: choosing the strength to add the steering artifact at: strength selection needs finite strengths, not inf; observed: --strengths 1,inf; fix: give --strengths finite numbers only, such as 0.5,1,2"
  passed a_strength_that_is_not_finite_is_refused
}

strengths_without_a_batch_are_refused() {
  # shellcheck disable=SC2086
  run 2 vector evaluate $EVALUATE --strengths 0.5,1 --max-sequence 64
  said "Error: choosing the strength to add the steering artifact at: --strengths needs --batch-size; $OWN_NAME assumes none; observed: --strengths given without --batch-size; fix: give --batch-size beside --strengths"
  # shellcheck disable=SC2086
  run 2 vector evaluate $EVALUATE --strengths 0.5,1 --batch-size 1
  said "Error: choosing the strength to add the steering artifact at: --strengths needs --max-sequence; $OWN_NAME assumes none; observed: --strengths given without --max-sequence; fix: give --max-sequence beside --strengths"
  passed strengths_without_a_batch_are_refused
}

a_batch_of_zero_is_refused() {
  # shellcheck disable=SC2086
  run 2 vector evaluate $EVALUATE --strengths 0.5,1 --batch-size 0 --max-sequence 64
  said "Error: choosing the strength to add the steering artifact at: strength selection requires batch size of at least one; observed: --batch-size 0; fix: give --batch-size at least 1"
  # shellcheck disable=SC2086
  run 2 vector evaluate $EVALUATE --strengths 0.5,1 --batch-size 1 --max-sequence 0
  said "Error: choosing the strength to add the steering artifact at: strength selection requires sequence limit of at least one; observed: --max-sequence 0; fix: give --max-sequence at least 1"
  passed a_batch_of_zero_is_refused
}

a_strength_that_is_not_finite_is_refused
strengths_without_a_batch_are_refused
a_batch_of_zero_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
