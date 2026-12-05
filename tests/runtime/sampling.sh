#!/bin/sh
# Real test of what shapes the program's `generate`'s draw beside --temperature and
# --top-p, and of how its answers end and are batched, through the built
# binary on the four-layer fixture:
#
# - --top-k 1 and --min-p 1 at temperature 1 keep only the most likely
#   token, so they draw the argmax answer; --repetition-penalty 1 and zero
#   penalties change nothing;
# - --stop ends the answer where the stop text first starts in it;
# - --batch-rows samples a prompt set together and answers exactly what it
#   answers one prompt at a time;
# - a setting out of its range is refused before any weight is read.
#
# Usage: tests/runtime/sampling.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=sampling
. "$(dirname "$0")/harness.sh"

PROMPT="describe the sea ."
ABSENT="$ROOT/no-such-model"
# drawn ARGS...: the eight-token answer to PROMPT with ARGS, in $drawn.
drawn() {
  run 0 generate --model "$MODEL" --prompt "$PROMPT" --max-new-tokens 8 --seed 3 "$@"
  drawn=$out
}

a_sampling_setting_out_of_range_is_refused() {
  run 2 generate --model "$ABSENT" --prompt "$PROMPT" --max-new-tokens 8 --temperature 1 --seed 3 --top-k 0
  said "Error: sampling a continuation: top_k 0 is not a whole number of at least 1, and the sampler takes no other; observed: top_k 0; fix: give top_k 40"
  run 2 generate --model "$ABSENT" --prompt "$PROMPT" --max-new-tokens 8 --temperature 1 --seed 3 --min-p 1.5
  said "Error: sampling a continuation: min_p 1.5 is not a number above 0 and at most 1, and the sampler takes no other; observed: min_p 1.5; fix: give min_p 0.05"
  run 2 generate --model "$ABSENT" --prompt "$PROMPT" --max-new-tokens 8 --temperature 1 --seed 3 --repetition-penalty 0
  said "Error: sampling a continuation: repetition_penalty 0 is not a finite number above 0, and the sampler takes no other; observed: repetition_penalty 0; fix: give repetition_penalty 1.1"
  passed a_sampling_setting_out_of_range_is_refused
}

keeping_only_the_most_likely_token_draws_the_argmax_answer() {
  # Setup: the argmax answer the draws below are held to.
  drawn --temperature 0
  greedy=$drawn
  drawn --temperature 1 --top-k 1
  [ "$drawn" = "$greedy" ] || fail "--top-k 1 drew '$drawn' where the argmax answer is '$greedy'"
  drawn --temperature 1 --min-p 1
  [ "$drawn" = "$greedy" ] || fail "--min-p 1 drew '$drawn' where the argmax answer is '$greedy'"
  passed keeping_only_the_most_likely_token_draws_the_argmax_answer
}

neutral_shaping_changes_nothing() {
  # Setup: the plain draw the shaped one is held to.
  drawn --temperature 1
  plain=$drawn
  drawn --temperature 1 --repetition-penalty 1 --frequency-penalty 0 --presence-penalty 0
  [ "$drawn" = "$plain" ] || fail "a repetition penalty of 1 and zero penalties drew '$drawn' where the plain draw is '$plain'"
  passed neutral_shaping_changes_nothing
}

a_stop_text_ends_the_answer_where_it_starts() {
  # Setup: the whole argmax answer the stop text cuts.
  drawn --temperature 0
  whole=$drawn
  # The stop text is the answer's third character, so the answer ends
  # before its first occurrence.
  stop=$(jq -rn --arg whole "$whole" '$whole[2:3]')
  [ -n "$stop" ] || fail "the argmax answer '$whole' is too short to stop in"
  expected=$(jq -rn --arg whole "$whole" --arg stop "$stop" '$whole[: ($whole | index($stop))]')
  drawn --temperature 0 --stop "$stop"
  [ "$drawn" = "$expected" ] || fail "--stop '$stop' answered '$drawn' where '$whole' cut at it is '$expected'"
  passed a_stop_text_ends_the_answer_where_it_starts
}

a_batched_prompt_set_answers_as_one_at_a_time() {
  jq -n '{prompts: ["describe the sea .", "question : describe the evening lake .", "describe the sea .", "answer : the lake"]}' >"$ROOT/prompts.json"
  # Setup: the answers sampled one prompt at a time.
  run 0 generate --model "$MODEL" --prompts "$ROOT/prompts.json" --output "$ROOT/alone.json" --max-new-tokens 6 --temperature 0 --seed 3
  run 0 generate --model "$MODEL" --prompts "$ROOT/prompts.json" --output "$ROOT/batched.json" --max-new-tokens 6 --temperature 0 --seed 3 --batch-rows 3
  cmp -s "$ROOT/alone.json" "$ROOT/batched.json" \
    || fail "the prompts sampled three at a time answered $(cat "$ROOT/batched.json") where one at a time they answer $(cat "$ROOT/alone.json")"
  passed a_batched_prompt_set_answers_as_one_at_a_time
}

a_sampling_setting_out_of_range_is_refused
keeping_only_the_most_likely_token_draws_the_argmax_answer
neutral_shaping_changes_nothing
a_stop_text_ends_the_answer_where_it_starts
a_batched_prompt_set_answers_as_one_at_a_time

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
