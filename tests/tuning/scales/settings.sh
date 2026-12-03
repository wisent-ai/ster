#!/bin/sh
# Real test of how the numbers every trainer takes fail (`<program>.tune.settings`)
# and what every run shares once its model is loaded (`<program>.tune.run`),
# through the built binary on the four-layer fixture.
#
# Each setting is refused with exit status 2 before anything is read: the
# runs name a model that does not exist, so a refusal that came after the
# model was looked for would say so instead. The run-wide causes are
# provoked by a sequence limit no example fits and a pair side the
# fixture's tokenizer turns into one token.
#
# Usage: tests/tuning/scales/settings.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=settings
. "$(dirname "$0")/../harness.sh"

ABSENT="$ROOT/no-such-model"

no_pass_is_refused_before_the_model_loads() {
  tune 2 sft "$SFT" --model "$ABSENT" --epochs 0
  said "Error: starting supervised fine-tuning: supervised fine-tuning requires at least one epoch; observed: --epochs 0; fix: give --epochs a count of at least 1"
  tune 2 grpo "$GRPO" --model "$ABSENT" --iterations 0
  said "Error: starting group-relative policy optimization: group-relative policy optimization requires at least one iteration; observed: --iterations 0"
  unsaid "finding model"
  passed no_pass_is_refused_before_the_model_loads
}

no_accumulation_is_refused_before_the_model_loads() {
  tune 2 dpo "$DPO" --model "$ABSENT" --accumulation 0
  said "Error: starting direct preference optimization: direct preference optimization requires an accumulation of at least one pair; observed: --accumulation 0"
  unsaid "finding model"
  passed no_accumulation_is_refused_before_the_model_loads
}

no_batch_is_refused_before_the_model_loads() {
  tune 2 reward "$REWARD" --model "$ABSENT" --batch-size 0
  said "Error: starting reward modeling: reward modeling requires a batch of at least one pair; observed: --batch-size 0"
  unsaid "finding model"
  passed no_batch_is_refused_before_the_model_loads
}

an_unusable_learning_rate_is_refused_before_the_model_loads() {
  tune 2 sft "$SFT" --model "$ABSENT" --learning-rate 0
  said "Error: starting supervised fine-tuning: supervised fine-tuning requires a finite learning rate above zero; observed: --learning-rate 0"
  tune 2 sft "$SFT" --model "$ABSENT" --learning-rate=-0.5
  said "observed: --learning-rate -0.5"
  tune 2 sft "$SFT" --model "$ABSENT" --learning-rate inf
  said "observed: --learning-rate inf"
  passed an_unusable_learning_rate_is_refused_before_the_model_loads
}

a_sequence_limit_below_two_is_refused_before_the_model_loads() {
  tune 2 sft "$SFT" --model "$ABSENT" --max-sequence 1
  said "Error: starting supervised fine-tuning: max_sequence must be at least two tokens, so that one token can predict another; observed: --max-sequence 1; fix: give --max-sequence at least 2, as many tokens as the longest example the run should train on"
  passed a_sequence_limit_below_two_is_refused_before_the_model_loads
}

a_limit_shorter_than_every_example_is_refused() {
  tune 1 sft "$SFT" --max-sequence 3
  said "Error: encoding the examples to train on: every example is longer than the sequence limit, so there is nothing to train on; observed: 8 examples, the shortest "
  said " tokens; the limit is 3 tokens, the lower of --max-sequence and the model's context"
  [ ! -e "$ROOT/sft/adapter.safetensors" ] || fail "a run that trained on nothing wrote an adapter"
  tune 1 dpo "$DPO" --max-sequence 3
  said "Error: encoding the pairs to train on: every pair is longer than the sequence limit"
  passed a_limit_shorter_than_every_example_is_refused
}

a_side_the_tokenizer_drops_is_refused() {
  jq '.pairs[0].positive = "calm"' "$ROOT/pairs.json" >"$ROOT/one-token.json"
  tune 1 dpo "$DPO" --pairs "$ROOT/one-token.json"
  said "Error: encoding pair 0: pair 0 chosen side encodes to one token, so there is nothing to predict; observed: chosen side \"calm\" encodes to the token ids ["
  passed a_side_the_tokenizer_drops_is_refused
}

an_unusable_gradient_norm_is_refused_before_the_model_loads() {
  tune 2 sft "$SFT" --model "$ABSENT" --max-grad-norm 0
  said "Error: starting supervised fine-tuning: supervised fine-tuning clips each step's whole gradient to --max-grad-norm, which must be a finite number above zero"
  said "observed: --max-grad-norm 0"
  tune 2 grpo "$GRPO" --model "$ABSENT" --max-grad-norm=-1
  said "Error: starting group-relative policy optimization: group-relative policy optimization clips each step's whole gradient"
  said "observed: --max-grad-norm -1"
  tune 2 reward "$REWARD" --model "$ABSENT" --max-grad-norm NaN
  said "observed: --max-grad-norm NaN"
  unsaid "finding model"
  passed an_unusable_gradient_norm_is_refused_before_the_model_loads
}

# A learning rate near the largest f32 makes the first step throw every
# adapter past the f32 range, so the second step's loss, and its gradient,
# are not numbers; clipping that gradient is refused before any tensor moves.
a_gradient_that_is_not_finite_is_refused() {
  tune 1 sft "$SFT" --learning-rate 1e38 --max-grad-norm 1
  said "the whole gradient of the step's loss has a norm that is not a finite number, so scaling it to --max-grad-norm 1 would write not-a-number into every trained tensor"
  [ ! -e "$ROOT/sft/adapter.safetensors" ] || fail "a diverged run wrote an adapter"
  passed a_gradient_that_is_not_finite_is_refused
}

a_clipped_run_trains() {
  tune 0 sft "$SFT" --max-grad-norm 1 --output "$ROOT/clipped/adapter.safetensors"
  [ -e "$ROOT/clipped/adapter.safetensors" ] || fail "a clipped run wrote no adapter"
  passed a_clipped_run_trains
}

an_optimizer_setting_out_of_range_is_refused() {
  tune 2 sft "$SFT" --model "$ABSENT" --weight-decay -1
  said "Error: starting the optimizer of supervised fine-tuning: --weight-decay -1 is not a finite number of at least 0, and AdamW takes no other; observed: --weight-decay -1; fix: give --weight-decay 0.01"
  tune 2 dpo "$DPO" --model "$ABSENT" --adam-beta1 1
  said "Error: starting the optimizer of direct preference optimization: --adam-beta1 1 is not a number from 0 up to but not including 1, and AdamW takes no other; observed: --adam-beta1 1; fix: give --adam-beta1 0.9"
  tune 2 reward "$REWARD" --model "$ABSENT" --adam-beta2 1.5
  said "observed: --adam-beta2 1.5; fix: give --adam-beta2 0.999"
  tune 2 sft "$SFT" --model "$ABSENT" --adam-epsilon 0
  said "Error: starting the optimizer of supervised fine-tuning: --adam-epsilon 0 is not a finite number above 0, and AdamW takes no other; observed: --adam-epsilon 0; fix: give --adam-epsilon 1e-8"
  unsaid "finding model"
  passed an_optimizer_setting_out_of_range_is_refused
}

the_optimizer_settings_are_recorded_and_used() {
  tune 0 sft "$SFT" --output "$ROOT/standard/adapter.safetensors"
  printf '%s' "$out" | jq -e '.report.optimizer == {weight_decay: 0.01, beta1: 0.9, beta2: 0.999, epsilon: 1e-8}' >/dev/null \
    || fail "a run naming no AdamW setting does not report the standard ones: $out"
  tune 0 sft "$SFT" --output "$ROOT/decayed/adapter.safetensors" --weight-decay 0.5 --adam-beta1 0.8 --adam-beta2 0.99 --adam-epsilon 1e-6
  printf '%s' "$out" | jq -e '.report.optimizer == {weight_decay: 0.5, beta1: 0.8, beta2: 0.99, epsilon: 1e-6}' >/dev/null \
    || fail "the run does not report the AdamW settings it was given: $out"
  jq -e '.train.optimizer == {weight_decay: 0.5, beta1: 0.8, beta2: 0.99, epsilon: 1e-6}' "$ROOT/decayed/adapter.json" >/dev/null \
    || fail "the sidecar does not record the AdamW settings: $(cat "$ROOT/decayed/adapter.json")"
  cmp -s "$ROOT/standard/adapter.safetensors" "$ROOT/decayed/adapter.safetensors" \
    && fail "other AdamW settings trained the same adapter as the standard ones"
  passed the_optimizer_settings_are_recorded_and_used
}

validation_without_its_pair_is_refused() {
  tune 2 sft "$SFT" --model "$ABSENT" --eval-every 2
  said "Error: scoring a held-out set during the run: the held-out set --eval-examples names is scored every --eval-every steps, so --eval-every needs --eval-examples; $OWN_NAME assumes neither; observed: --eval-every given without --eval-examples; fix: give both --eval-examples and --eval-every, or neither and no --keep best"
  tune 2 sft "$SFT" --model "$ABSENT" --keep best
  said "observed: --keep best given without --eval-examples"
  tune 2 dpo "$DPO" --model "$ABSENT" --eval-pairs "$ROOT/pairs.json"
  said "Error: scoring a held-out set during the run: the held-out set --eval-pairs names is scored every --eval-every steps, so --eval-pairs needs --eval-every"
  unsaid "finding model"
  passed validation_without_its_pair_is_refused
}

an_unknown_keep_is_refused() {
  tune 2 sft "$SFT" --model "$ABSENT" --eval-examples "$ROOT/examples.json" --eval-every 2 --keep worst
  said "Error: reading which weights the run writes: --keep worst is neither last, the weights of the last step, nor best, those of the lowest held-out loss; observed: --keep worst; fix: give --keep last or --keep best"
  unsaid "finding model"
  passed an_unknown_keep_is_refused
}

no_pass_is_refused_before_the_model_loads
no_accumulation_is_refused_before_the_model_loads
no_batch_is_refused_before_the_model_loads
an_unusable_learning_rate_is_refused_before_the_model_loads
a_sequence_limit_below_two_is_refused_before_the_model_loads
a_limit_shorter_than_every_example_is_refused
a_side_the_tokenizer_drops_is_refused
an_unusable_gradient_norm_is_refused_before_the_model_loads
a_gradient_that_is_not_finite_is_refused
a_clipped_run_trains
an_optimizer_setting_out_of_range_is_refused
the_optimizer_settings_are_recorded_and_used
validation_without_its_pair_is_refused
an_unknown_keep_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
