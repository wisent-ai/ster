#!/bin/sh
# Real test of the program's `tune reft` (`<program>.tune.reft`) and the intervention
# The program's `generate --intervention` applies, through the built binary on the
# four-layer fixture:
#
# - the learned edit lowers the completion loss from the first epoch to the
#   last, and its file is rank rows of the model's width at its layer;
# - an edit whose up rows are zero is the identity: generation under it
#   answers as generation without it;
# - an edit of no rank, examples that all run long, an example with images,
#   an intervention that is not one and one learned on another model are
#   refused.
#
# Usage: tests/tuning/verbs/reft.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=reft
. "$(dirname "$0")/../harness.sh"

ABSENT="$ROOT/no-such-model"
REFT="--model $MODEL --examples $ROOT/examples.json --layer 1 --rank 4 --epochs 6 --learning-rate 0.05 --max-sequence 64 --seed 1 --chat-template off"
GREEDY="--max-new-tokens 5 --temperature 0 --seed 1 --chat-template off"
PROMPT="describe the sea ."

the_edit_lowers_the_completion_loss() {
  tune 0 reft "$REFT" --output "$ROOT/edit.json"
  printf '%s' "$out" | jq -e '.layer == 1 and .rank == 4 and (.epoch_losses | length) == 6 and .epoch_losses[-1] < .epoch_losses[0]' >/dev/null \
    || fail "the learned edit did not lower the completion loss: $out"
  jq -e '.method == "direft" and .layer == 1 and .rank == 4 and .hidden_size == 64
    and (.down | length) == 4 and all(.down[]; length == 64) and (.up | length) == 4 and (.bias | length) == 4' \
    "$ROOT/edit.json" >/dev/null || fail "the intervention is not rank rows of the model's width: $(head -c 400 "$ROOT/edit.json")"
  # shellcheck disable=SC2086
  run 0 generate --model "$MODEL" --prompt "$PROMPT" $GREEDY --intervention "$ROOT/edit.json"
  passed the_edit_lowers_the_completion_loss
}

an_edit_writing_nothing_is_the_identity() {
  jq '.up = [.up[] | map(0)] | .bias = [.bias[] | 3]' "$ROOT/edit.json" >"$ROOT/still.json"
  # shellcheck disable=SC2086
  run 0 generate --model "$MODEL" --prompt "$PROMPT" $GREEDY
  plain=$out
  # shellcheck disable=SC2086
  run 0 generate --model "$MODEL" --prompt "$PROMPT" $GREEDY --intervention "$ROOT/still.json"
  [ "$out" = "$plain" ] || fail "an edit with zero up rows changed the answer from '$plain' to '$out'"
  passed an_edit_writing_nothing_is_the_identity
}

an_edit_of_no_rank_is_refused() {
  tune 2 reft "$REFT" --model "$ABSENT" --rank 0 --output "$ROOT/none.json"
  said "Error: learning a representation edit: the edit is rank 0, and an edit of rank 0 moves no state; observed: --rank 0; fix: give --rank at least 1, such as --rank 4"
  passed an_edit_of_no_rank_is_refused
}

examples_that_all_run_long_are_refused() {
  count=$(jq '.examples | length' "$ROOT/examples.json")
  tune 1 reft "$REFT" --max-sequence 2 --output "$ROOT/none.json"
  said "Error: learning a representation edit from $ROOT/examples.json: every one of its $count examples is longer than --max-sequence 2 tokens, so no step has an example to learn from"
  [ ! -e "$ROOT/none.json" ] || fail "a refused run wrote $ROOT/none.json"
  passed examples_that_all_run_long_are_refused
}

an_example_with_images_is_refused() {
  : >"$ROOT/sea.png"
  jq --arg image "$ROOT/sea.png" '.examples[1].images = [$image]' "$ROOT/examples.json" >"$ROOT/pictured.json"
  tune 1 reft "$REFT" --examples "$ROOT/pictured.json" --output "$ROOT/none.json"
  said "Error: learning a representation edit from $ROOT/pictured.json: example 1 shows 1 images, and a representation edit is learned on text examples alone"
  passed an_example_with_images_is_refused
}

an_intervention_that_is_not_one_is_refused() {
  jq '.bias = [1, 2]' "$ROOT/edit.json" >"$ROOT/short.json"
  # shellcheck disable=SC2086
  run 1 generate --model "$MODEL" --prompt "$PROMPT" $GREEDY --intervention "$ROOT/short.json"
  said "Error: reading the intervention $ROOT/short.json: its down and up are not rank rows of hidden size values, or its bias not rank values; observed: $ROOT/short.json: rank 4, hidden size 64"
  passed an_intervention_that_is_not_one_is_refused
}

an_intervention_of_another_model_is_refused() {
  jq '.model = "elsewhere/tiny"' "$ROOT/edit.json" >"$ROOT/foreign.json"
  # shellcheck disable=SC2086
  run 1 generate --model "$MODEL" --prompt "$PROMPT" $GREEDY --intervention "$ROOT/foreign.json"
  said "Error: applying the intervention $ROOT/foreign.json to $MODEL: it was learned on elsewhere/tiny (64 wide, layer 1), and $MODEL is 64 wide with 4 layers, so it edits states it never read"
  passed an_intervention_of_another_model_is_refused
}

the_edit_lowers_the_completion_loss
an_edit_writing_nothing_is_the_identity
an_edit_of_no_rank_is_refused
examples_that_all_run_long_are_refused
an_example_with_images_is_refused
an_intervention_that_is_not_one_is_refused
an_intervention_of_another_model_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
