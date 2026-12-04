#!/bin/sh
# Real test of dynamic sampling (`--resample-uniform-groups`) through
# The program's `tune grpo` on the four-layer fixture.
#
# With --max-new-tokens 1 every completion draws exactly one token, so
# under the length reward every group's rewards are equal and every group
# is dropped: a cap on extra draws is spent and refused by name, and a cap
# past the prompt set leaves an iteration with nothing to step on, refused
# by name too. Under a reward artifact trained on docs/examples/pairs.json,
# whose head scores each completion on a continuous scale, a group's
# rewards are equal only if its four completions are, and the run steps
# only on groups whose rewards differ.
#
# Usage: tests/tuning/updates/resample.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=resample
. "$(dirname "$0")/../harness.sh"

UNIFORM="--max-new-tokens 1 --resample-uniform-groups --groups-per-step 1"

no_adapter() {
  [ ! -e "$ROOT/grpo/adapter.safetensors" ] || fail "a refused run wrote an adapter"
}

# One prompt drawn, then two more, each group of one-token completions.
a_spent_resampling_cap_is_refused() {
  # shellcheck disable=SC2086
  tune 1 grpo "$GRPO" $UNIFORM --max-extra-draws 2
  said "Error: drawing the groups of optimizer step 1: dynamic sampling drew the 2 extra prompts --max-extra-draws allows and holds 0 of the 1 groups whose rewards differ that --groups-per-step asks for; observed: prompts drawn 3; groups whose rewards were all equal 3; fix: raise --max-extra-draws, lower --groups-per-step, or give a reward that tells this policy's completions apart"
  no_adapter
  passed a_spent_resampling_cap_is_refused
}

# All six prompts drawn, the cap never reached, no group to step on.
an_iteration_of_uniform_groups_is_refused() {
  # shellcheck disable=SC2086
  tune 1 grpo "$GRPO" $UNIFORM --max-extra-draws 10
  said "Error: drawing the groups of iteration 1: dynamic sampling drew every prompt of the iteration and every group's rewards were all equal, so the iteration has no group to step on; observed: groups whose rewards were all equal 6; --max-extra-draws 10; fix: give a reward that tells this policy's completions apart, or raise --temperature or --max-new-tokens so its completions differ"
  no_adapter
  passed an_iteration_of_uniform_groups_is_refused
}

# Two prompts a step, more drawn while fewer than two groups differ: every
# group the run stepped on has a spread, and no step held more than two.
uniform_groups_are_dropped_and_drawn_again() {
  tune 0 reward "$REWARD"
  tune 0 grpo "$GRPO" --reward "$ROOT/reward/adapter.safetensors" --group 4 --max-new-tokens 4 \
    --rollout-batch 8 --accumulation 2 --resample-uniform-groups --groups-per-step 2 --max-extra-draws 4
  printf '%s' "$out" | jq -e '.report
    | .objective.resample == {groups_per_step: 2, max_extra_draws: 4}
    and (.history | length) == 1 and .steps >= 1 and .steps <= 3
    and .history[0].groups >= 1 and .history[0].groups <= 2 * .steps
    and .history[0].groups + .history[0].dropped_groups <= 6
    and .history[0].completions == 4 * .history[0].groups
    and .history[0].reward_spread > 0' >/dev/null \
    || fail "the dynamically sampled run is not one: $out"
  [ -e "$ROOT/grpo/adapter.safetensors" ] || fail "the run wrote no adapter"
  passed uniform_groups_are_dropped_and_drawn_again
}

a_spent_resampling_cap_is_refused
an_iteration_of_uniform_groups_is_refused
uniform_groups_are_dropped_and_drawn_again

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
