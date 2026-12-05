#!/bin/sh
# Real test of how the per-token objective of policy optimization fails
# before anything is read (`<program>.tune.update`), through the built binary:
# the updates and mini-batches one rollout batch takes, the clip that bounds
# them, the truncated importance cap, the overlong buffer and the
# checkpoints between batches. Every run names a model that does not
# exist, so a refusal that came after the model was looked for would say so
# instead. Dynamic sampling is tested in resample.sh beside this file.
#
# Usage: tests/tuning/updates/refusals.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=updates
. "$(dirname "$0")/../harness.sh"

ABSENT="$ROOT/no-such-model"
STARTING="Error: starting group-relative policy optimization:"
CLIPPED="--clip-low 0.2 --clip-high 0.28"

# refused FLAGS...: policy optimization of the absent model with FLAGS,
# refused with status 2 before the model is looked for.
refused() {
  tune 2 grpo "$GRPO" --model "$ABSENT" "$@"
  [ ! -e "$ROOT/grpo/adapter.safetensors" ] || fail "a refused run wrote an adapter"
}
# The fix every unclipped run of several updates is given.
UNCLIPPED_FIX="DAPO clips the token ratio at 0.2 below and 0.28 above, GSPO the sequence ratio at 0.0003 and 0.0004"

a_count_of_zero_is_refused_before_the_model_loads() {
  refused --updates-per-batch 0
  said "$STARTING group-relative policy optimization requires --updates-per-batch of at least one; observed: --updates-per-batch 0; fix: give --updates-per-batch a count of at least 1"
  refused --mini-batches 0
  said "$STARTING group-relative policy optimization requires --mini-batches of at least one; observed: --mini-batches 0; fix: give --mini-batches a count of at least 1"
  refused --resample-uniform-groups --groups-per-step 0 --max-extra-draws 1
  said "$STARTING group-relative policy optimization requires --groups-per-step of at least one; observed: --groups-per-step 0; fix: give --groups-per-step a count of at least 1"
  passed a_count_of_zero_is_refused_before_the_model_loads
}

several_updates_without_a_clip_are_refused() {
  refused --updates-per-batch 2
  said "$STARTING 2 optimizer steps on one rollout batch move the policy away from the one that sampled it, and only a clipped ratio bounds how far a token's weight follows it; observed: --updates-per-batch 2; --mini-batches 1; --ratio token; no --clip-low or --clip-high; fix: give --clip-low and --clip-high: $UNCLIPPED_FIX"
  # shellcheck disable=SC2086
  refused --updates-per-batch 2 --ratio sequence $CLIPPED
  said "$STARTING --clip-low clips the token ratio, and --ratio sequence computes the other one, so the bound would clip nothing; observed: --clip-low 0.2; --ratio sequence; fix: give --ratio token, or leave --clip-low out"
  refused --updates-per-batch 3 --ratio sequence
  said "$STARTING 3 optimizer steps on one rollout batch move the policy away from the one that sampled it, and only a clipped ratio bounds how far a token's weight follows it; observed: --updates-per-batch 3; --mini-batches 1; --ratio sequence; no --sequence-clip-low or --sequence-clip-high; fix: give --sequence-clip-low and --sequence-clip-high: $UNCLIPPED_FIX"
  passed several_updates_without_a_clip_are_refused
}

an_unusable_clip_is_refused_before_the_model_loads() {
  refused --clip-low 1 --clip-high 0.28
  said "$STARTING a clip bound is how far the ratio may move from one, so --clip-low must be a finite number above zero, and a lower bound below one, because a ratio is never negative; observed: --clip-low 1; fix: give --clip-low a finite number above zero, below 1 for a -low bound"
  refused --clip-low 0.2 --clip-high 0
  said "$STARTING a clip bound is how far the ratio may move from one, so --clip-high must be a finite number above zero, and a lower bound below one, because a ratio is never negative; observed: --clip-high 0; fix: give --clip-high a finite number above zero, below 1 for a -low bound"
  refused --ratio sequence --sequence-clip-low 0.0003 --sequence-clip-high NaN
  said "$STARTING a clip bound is how far the ratio may move from one, so --sequence-clip-high must be a finite number above zero, and a lower bound below one, because a ratio is never negative; observed: --sequence-clip-high NaN; fix: give --sequence-clip-high a finite number above zero, below 1 for a -low bound"
  passed an_unusable_clip_is_refused_before_the_model_loads
}

a_clip_of_the_other_ratio_is_refused() {
  refused --sequence-clip-low 0.0003 --sequence-clip-high 0.0004
  said "$STARTING --sequence-clip-low clips the sequence ratio, and --ratio token computes the other one, so the bound would clip nothing; observed: --sequence-clip-low 0.0003; --ratio token; fix: give --ratio sequence, or leave --sequence-clip-low out"
  passed a_clip_of_the_other_ratio_is_refused
}

more_mini_batches_than_groups_are_refused() {
  # shellcheck disable=SC2086
  refused --mini-batches 2 $CLIPPED
  said "$STARTING each mini-batch steps on at least one of the step's 1 groups, so 2 mini-batches would leave some with nothing to step on; observed: --mini-batches 2; --accumulation 1; fix: give --mini-batches at most 1"
  # shellcheck disable=SC2086
  refused --mini-batches 3 $CLIPPED --accumulation 4 --resample-uniform-groups --groups-per-step 2 --max-extra-draws 1
  said "$STARTING each mini-batch steps on at least one of the step's 2 groups, so 3 mini-batches would leave some with nothing to step on; observed: --mini-batches 3; --groups-per-step 2; fix: give --mini-batches at most 2"
  passed more_mini_batches_than_groups_are_refused
}

an_unusable_tis_cap_is_refused_before_the_model_loads() {
  refused --tis-cap 0
  said "$STARTING each token's importance weight between the trainer and the sampler is truncated at --tis-cap, which must be a finite number above zero; observed: --tis-cap 0; fix: give --tis-cap a finite number above zero; Yao et al. truncate at 2"
  refused --tis-cap inf
  said "$STARTING each token's importance weight between the trainer and the sampler is truncated at --tis-cap, which must be a finite number above zero; observed: --tis-cap inf; fix: give --tis-cap a finite number above zero; Yao et al. truncate at 2"
  passed an_unusable_tis_cap_is_refused_before_the_model_loads
}

an_overlong_buffer_past_the_budget_is_refused() {
  refused --overlong-buffer 3
  said "$STARTING the overlong penalty grows over the last --overlong-buffer tokens before --max-new-tokens, so the buffer holds at least one token and no more than the budget; observed: --overlong-buffer 3; --max-new-tokens 2; fix: give --overlong-buffer from 1 to 2"
  refused --overlong-buffer 0
  said "$STARTING the overlong penalty grows over the last --overlong-buffer tokens before --max-new-tokens, so the buffer holds at least one token and no more than the budget; observed: --overlong-buffer 0; --max-new-tokens 2; fix: give --overlong-buffer from 1 to 2"
  passed an_overlong_buffer_past_the_budget_is_refused
}

a_checkpoint_inside_a_batch_is_refused() {
  # shellcheck disable=SC2086
  refused --updates-per-batch 2 $CLIPPED --checkpoint "$ROOT/checkpoints" --checkpoint-every 3
  said "$STARTING a checkpoint is written between rollout batches, and each batch takes 2 optimizer steps, so --checkpoint-every must count whole batches; observed: --checkpoint-every 3; --updates-per-batch 2; --mini-batches 1; fix: give --checkpoint-every a multiple of 2"
  passed a_checkpoint_inside_a_batch_is_refused
}

a_count_of_zero_is_refused_before_the_model_loads
several_updates_without_a_clip_are_refused
an_unusable_clip_is_refused_before_the_model_loads
a_clip_of_the_other_ratio_is_refused
more_mini_batches_than_groups_are_refused
an_unusable_tis_cap_is_refused_before_the_model_loads
an_overlong_buffer_past_the_budget_is_refused
a_checkpoint_inside_a_batch_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
