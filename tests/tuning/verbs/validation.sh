#!/bin/sh
# Real test of scoring a held-out set while a run trains, on the four-layer
# fixture: the program's `tune sft --eval-examples --eval-every` scores the held-out
# examples after every --eval-every steps and after the last, each score the
# loss the program's `tune evaluate` gives the weights of that step; `--keep last`
# writes the last step's weights and `--keep best` those of the lowest
# held-out loss; the program's `tune dpo --eval-pairs` scores held-out pairs the same
# way. Their refusals are tested in tests/tuning/scales/settings.sh.
#
# Usage: tests/tuning/verbs/validation.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=validation
. "$(dirname "$0")/../harness.sh"

# The held-out examples are the training examples, so every score is the
# loss of a set the program tune evaluate can be asked for. Eight examples, one a
# step, are eight steps; scored after steps 3, 6 and 8.
HELD="--eval-examples $ROOT/examples.json --eval-every 3"
# evaluated ADAPTER: the held-out examples' loss with ADAPTER attached.
evaluated() {
  run 0 tune evaluate --model "$MODEL" --adapter "$1" --examples "$ROOT/examples.json" --max-sequence 64 --batch-size 1
  printf '%s' "$out" | jq .loss
}
close() {
  jq -n -e --argjson a "$1" --argjson b "$2" '($a - $b | fabs) < 0.0001' >/dev/null || fail "$3: $1 against $2"
}

the_last_steps_weights_score_the_last_held_out_loss() {
  # shellcheck disable=SC2086
  tune 0 sft "$SFT" --output "$ROOT/last/adapter.safetensors" --learning-rate 0.05 $HELD --keep last
  printf '%s' "$out" | jq -e '.report.validation | .every == 3 and .keep == "last"
    and ([.evaluations[].step] == [3, 6, 8]) and .kept_step == 8
    and .best_loss == ([.evaluations[].loss] | min)' >/dev/null \
    || fail "the run did not score the held-out set after steps 3, 6 and 8: $out"
  last=$(printf '%s' "$out" | jq '.report.validation.evaluations[-1].loss')
  close "$(evaluated "$ROOT/last/adapter.safetensors")" "$last" "the adapter of the last step scores otherwise than the last held-out score"
  passed the_last_steps_weights_score_the_last_held_out_loss
}

the_best_steps_weights_are_kept() {
  # shellcheck disable=SC2086
  tune 0 sft "$SFT" --output "$ROOT/best/adapter.safetensors" --learning-rate 0.05 $HELD --keep best
  printf '%s' "$out" | jq -e '.report.validation | .keep == "best" and .kept_step == .best_step
    and .best_loss == ([.evaluations[].loss] | min)
    and ([.evaluations[] | select(.step == $kept)] | length) == 1' --argjson kept "$(printf '%s' "$out" | jq .report.validation.kept_step)" >/dev/null \
    || fail "the run did not keep the step of its lowest held-out loss: $out"
  best=$(printf '%s' "$out" | jq '.report.validation.best_loss')
  close "$(evaluated "$ROOT/best/adapter.safetensors")" "$best" "the kept adapter scores otherwise than the lowest held-out score"
  [ "$(jq -cS .train "$ROOT/best/adapter.json")" = "$(printf '%s' "$out" | jq -cS .report)" ] \
    || fail "the sidecar's train record is not the report the run printed: $out"
  passed the_best_steps_weights_are_kept
}

held_out_pairs_are_scored_during_preference_optimization() {
  # shellcheck disable=SC2086
  tune 0 dpo "$DPO" --output "$ROOT/dpo/adapter.safetensors" --eval-pairs "$ROOT/pairs.json" --eval-every 2 --keep best
  steps=$(printf '%s' "$out" | jq .report.steps)
  printf '%s' "$out" | jq -e --argjson steps "$steps" '.report.validation | .every == 2
    and ([.evaluations[].step] == ([range(2; $steps + 1; 2)] + (if $steps % 2 == 0 then [] else [$steps] end)))
    and .kept_step == .best_step and .best_loss == ([.evaluations[].loss] | min)
    and all(.evaluations[]; .loss | isinfinite | not)' >/dev/null \
    || fail "the preference run did not score its held-out pairs every 2 steps and after the last: $out"
  passed held_out_pairs_are_scored_during_preference_optimization
}

a_run_without_a_held_out_set_reports_none() {
  tune 0 sft "$SFT" --output "$ROOT/plain/adapter.safetensors"
  printf '%s' "$out" | jq -e '.report | has("validation") | not' >/dev/null \
    || fail "a run without a held-out set reported one: $out"
  passed a_run_without_a_held_out_set_reports_none
}

the_last_steps_weights_score_the_last_held_out_loss
the_best_steps_weights_are_kept
held_out_pairs_are_scored_during_preference_optimization
a_run_without_a_held_out_set_reports_none

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
