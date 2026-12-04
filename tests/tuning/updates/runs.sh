#!/bin/sh
# Real test of the per-token objective's flags through the program's `tune grpo` on
# the four-layer fixture under the length reward: a run given none reports
# the objective the loop always had, and runs that take several updates
# per rollout batch, under the token ratio with DAPO's clip-higher and
# token-level loss or under GSPO's sequence ratio, take every step they
# declare and write their adapter.
#
# Usage: tests/tuning/updates/runs.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=objective-runs
. "$(dirname "$0")/../harness.sh"

the_defaults_report_the_objective_the_loop_always_had() {
  tune 0 grpo "$GRPO"
  printf '%s' "$out" | jq -e '.report | .objective == {updates_per_batch: null, mini_batches: null,
    clip: null, sequence_clip: null, aggregate: "sequence", advantage_scale: "std", ratio: "token",
    resample: null, overlong_buffer: null, mask_truncated: false, tis_cap: null}
    and .steps == 6 and .history[0].dropped_groups == 0' >/dev/null \
    || fail "a run without the flags reports another objective: $out"
  passed the_defaults_report_the_objective_the_loop_always_had
}

# Three rollout batches of two prompts, each stepped on twice in two
# mini-batches: twelve steps.
several_clipped_updates_take_every_declared_step() {
  tune 0 grpo "$GRPO" --accumulation 2 --updates-per-batch 2 --mini-batches 2 --clip-low 0.2 \
    --clip-high 0.28 --aggregate token --advantage-scale none --tis-cap 2 --overlong-buffer 1
  printf '%s' "$out" | jq -e '.report | .steps == 12 and .objective.updates_per_batch == 2
    and .objective.mini_batches == 2 and .objective.clip == {low: 0.2, high: 0.28}
    and .objective.aggregate == "token" and .objective.advantage_scale == "none"
    and .objective.tis_cap == 2 and .objective.overlong_buffer == 1
    and (.final_loss | type) == "number"' >/dev/null \
    || fail "the clipped run is not one: $out"
  [ -e "$ROOT/grpo/adapter.safetensors" ] || fail "the clipped run wrote no adapter"
  passed several_clipped_updates_take_every_declared_step
}

# Six batches of one prompt, each stepped on twice under GSPO's clip.
the_sequence_ratio_takes_every_declared_step() {
  tune 0 grpo "$GRPO" --output "$ROOT/gspo/adapter.safetensors" --updates-per-batch 2 --ratio sequence \
    --sequence-clip-low 0.0003 --sequence-clip-high 0.0004
  printf '%s' "$out" | jq -e '.report | .steps == 12 and .objective.ratio == "sequence"
    and .objective.sequence_clip == {low: 0.0003, high: 0.0004}' >/dev/null \
    || fail "the sequence-ratio run is not one: $out"
  [ -e "$ROOT/gspo/adapter.safetensors" ] || fail "the sequence-ratio run wrote no adapter"
  passed the_sequence_ratio_takes_every_declared_step
}

# With --max-new-tokens 1 every completion runs to its budget, so
# --mask-truncated leaves every one out.
an_iteration_of_truncated_completions_is_refused() {
  tune 1 grpo "$GRPO" --output "$ROOT/masked/adapter.safetensors" --max-new-tokens 1 --mask-truncated
  said "Error: stepping on the groups of iteration 1: every completion of the iteration ran to --max-new-tokens and --mask-truncated leaves every such completion out of the loss, so the iteration has no token to step on; observed: --mask-truncated; --max-new-tokens 1; fix: raise --max-new-tokens so completions can end on their own, or leave --mask-truncated out"
  [ ! -e "$ROOT/masked/adapter.safetensors" ] || fail "a refused run wrote an adapter"
  passed an_iteration_of_truncated_completions_is_refused
}

the_defaults_report_the_objective_the_loop_always_had
several_clipped_updates_take_every_declared_step
the_sequence_ratio_takes_every_declared_step
an_iteration_of_truncated_completions_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
