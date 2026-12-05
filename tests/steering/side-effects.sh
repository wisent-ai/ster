#!/bin/sh
# Real test of what each strength costs on neutral text (`<program> vector
# evaluate --strengths --neutral --neutral-tokens`, `<program>.tune.strength`
# neutral-unpaired, setting-zero), through the built binary on the
# four-layer fixture with a direction the program's `vector train` fits on it:
#
# - adding a direction at strength 0 adds nothing, so its divergence from
#   the unsteered model is exactly 0 and the continuations are exactly as
#   likely; a strength that moves the stream diverges by more than 0;
# - the report names the neutral prompts, their length and the tokens
#   measured, and the same numbers come back through `<program> request
#   vector/evaluate`;
# - neutral prompts without a length, a length without prompts, and a
#   length of 0 are refused before any weight is read.
#
# Usage: tests/steering/side-effects.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=steering-side-effects . "$(dirname "$0")/../runtime/harness.sh"
PAIRS=docs/examples/pairs.json
NEUTRAL=docs/examples/prompts.json

run 0 vector train --model "$MODEL" --chat-template off --pairs "$PAIRS" --output "$ROOT/calm.json" --layers 2
EVALUATE="vector evaluate --model $MODEL --chat-template off --pairs $PAIRS --vector $ROOT/calm.json --batch-size 4 --max-sequence 64"

strength_zero_costs_nothing_on_neutral_text() {
  # shellcheck disable=SC2086
  run 0 $EVALUATE --strengths 0,40 --neutral "$NEUTRAL" --neutral-tokens 3
  echo "$out" | jq -e '.strength.neutral.prompts == 2 and .strength.neutral.tokens == 3
    and .strength.neutral.measured_tokens >= 1 and .strength.neutral.measured_tokens <= 6' >/dev/null \
    || fail "the report does not name the neutral prompts and tokens measured: $out"
  echo "$out" | jq -e '.strength.candidates[0] | .strength == 0 and .neutral_kl == 0 and .neutral_nll_delta == 0' >/dev/null \
    || fail "strength 0 diverged from the unsteered model: $out"
  echo "$out" | jq -e '.strength.candidates[1] | .strength == 40 and .neutral_kl > 0' >/dev/null \
    || fail "strength 40 did not diverge from the unsteered model: $out"
  cli=$(echo "$out" | jq -c '.strength')
  request vector/evaluate "{\"model\": \"$MODEL\", \"chatTemplate\": \"off\", \"pairs\": \"$PAIRS\", \"vector\": \"$ROOT/calm.json\",
    \"strengths\": [0, 40], \"batchSize\": 4, \"maxSequence\": 64, \"neutral\": \"$NEUTRAL\", \"neutralTokens\": 3}"
  [ "$status" -eq 0 ] || fail "the request was refused: $out"
  [ "$(echo "$result" | jq -c '.json.strength')" = "$cli" ] \
    || fail "the request measured otherwise than the CLI: $result"
  passed strength_zero_costs_nothing_on_neutral_text
}

without_neutral_prompts_nothing_is_measured_on_them() {
  # shellcheck disable=SC2086
  run 0 $EVALUATE --strengths 0,40
  echo "$out" | jq -e '.strength.neutral == null and all(.strength.candidates[]; .neutral_kl == null and .neutral_nll_delta == null)' >/dev/null \
    || fail "a selection without neutral prompts reported neutral numbers: $out"
  passed without_neutral_prompts_nothing_is_measured_on_them
}

neutral_prompts_without_a_length_are_refused() {
  # shellcheck disable=SC2086
  run 2 vector evaluate --model "$ROOT/absent" --pairs "$PAIRS" --vector "$ROOT/calm.json" --batch-size 4 --max-sequence 64 \
    --strengths 0,40 --neutral "$NEUTRAL"
  said "Error: measuring what each strength does to neutral text: --neutral and --neutral-tokens go together: the prompts continued and how many tokens each continuation holds; $OWN_NAME assumes neither; observed: --neutral given without --neutral-tokens; fix: give both --neutral and --neutral-tokens, or neither"
  run 2 vector evaluate --model "$ROOT/absent" --pairs "$PAIRS" --vector "$ROOT/calm.json" --batch-size 4 --max-sequence 64 \
    --strengths 0,40 --neutral-tokens 3
  said "Error: measuring what each strength does to neutral text: --neutral and --neutral-tokens go together: the prompts continued and how many tokens each continuation holds; $OWN_NAME assumes neither; observed: --neutral-tokens given without --neutral; fix: give both --neutral and --neutral-tokens, or neither"
  request vector/evaluate "{\"model\": \"$ROOT/absent\", \"pairs\": \"$PAIRS\", \"vector\": \"$ROOT/calm.json\",
    \"strengths\": [0, 40], \"batchSize\": 4, \"maxSequence\": 64, \"neutral\": \"$NEUTRAL\"}"
  [ "$(echo "$result" | jq -r .json.cause.id)" = neutral-unpaired ] || fail "the request was not refused as neutral-unpaired: $result"
  passed neutral_prompts_without_a_length_are_refused
}

a_neutral_length_of_zero_is_refused() {
  run 2 vector evaluate --model "$ROOT/absent" --pairs "$PAIRS" --vector "$ROOT/calm.json" --batch-size 4 --max-sequence 64 \
    --strengths 0,40 --neutral "$NEUTRAL" --neutral-tokens 0
  said "Error: choosing the strength to add the steering artifact at: strength selection requires neutral continuation length of at least one; observed: --neutral-tokens 0; fix: give --neutral-tokens at least 1"
  passed a_neutral_length_of_zero_is_refused
}

strength_zero_costs_nothing_on_neutral_text
without_neutral_prompts_nothing_is_measured_on_them
neutral_prompts_without_a_length_are_refused
a_neutral_length_of_zero_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
