#!/bin/sh
# Real test of what `<program> tune reward`, `<program> tune grpo` and `<program> tune
# decide` write when they train: the safetensors file and its sidecar, read
# back from disk, against the report each run prints. Reward modeling and
# policy optimization train on the four-layer fixture, over
# docs/examples/pairs.json and docs/examples/tuning/grpo-prompts.json with
# the length reward; decision training on a copy of the fixture whose
# vocabulary adds the answer letters A, B and C, as tests/decide/harness.sh
# writes it, over two labelled decisions. Their refusals are tested in
# tests/tuning/scales/settings.sh, tests/tuning/runs/objectives.sh,
# reward.sh and tests/tuning/journeys/checkpoints.mjs.
#
# Usage: tests/tuning/verbs/trainers.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=trainers
. "$(dirname "$0")/../harness.sh"

# factors FILE: the tensors of the safetensors FILE, by name, dtype and shape.
factors() {
  header "$1" | jq -c '[to_entries[] | select(.key != "__metadata__")
    | {key, dtype: .value.dtype, shape: .value.shape}] | sort_by(.key)'
}
# adapter_factors: the sixteen f32 factors rank 2 trains on the query (64
# outputs) and value (32 outputs) projections of four 64-wide layers.
adapter_factors() {
  jq -n -c '[range(4) as $layer | ({target: "query", rows: 64}, {target: "value", rows: 32}) as $p
    | {key: "layers.\($layer).\($p.target).a", dtype: "F32", shape: [2, 64]},
      {key: "layers.\($layer).\($p.target).b", dtype: "F32", shape: [$p.rows, 2]}] | sort_by(.key)'
}
# written OUTPUT KIND MODEL: the run printed OUTPUT as its path, and the
# sidecar beside OUTPUT is a KIND trained on MODEL at rank 2 whose train
# record is the report the run printed.
written() {
  sidecar="${1%.safetensors}.json"
  [ "$(printf '%s' "$out" | jq -r .path)" = "$1" ] || fail "the run reported another path than $1: $out"
  jq -e --arg kind "$2" --arg model "$3" '.schema_version == 1 and .product == "'"${OWN_ID}"'"
    and .kind == $kind and .model == $model and .model_revision == null and .rank == 2
    and .alpha == 4 and .targets == ["query", "value"] and .layers == [0, 1, 2, 3]
    and .hidden_size == 64' "$sidecar" >/dev/null \
    || fail "the sidecar $sidecar is not that of the run: $(cat "$sidecar")"
  [ "$(jq -cS .train "$sidecar")" = "$(printf '%s' "$out" | jq -cS .report)" ] \
    || fail "the sidecar's train record differs from the report the run printed"
}

# Reward modeling trains the adapters and a one-row head over the 64-wide
# residual stream, both in the one file.
a_reward_run_writes_its_model_and_sidecar() {
  tune 0 reward "$REWARD"
  written "$ROOT/reward/adapter.safetensors" reward "$MODEL"
  printf '%s' "$out" | jq -e '.report | .pairs == 8 and .trained_pairs == 8 and .skipped_long == 0
    and .epochs == 1 and .steps == 8 and .batch == 1 and .accumulation == 1
    and .trainable_tensors == 17 and .trainable_parameters == 1856
    and .accuracy >= 0 and .accuracy <= 1 and .tied_pairs <= 8 and .precision == "f32"
    and (.first_loss | type) == "number" and (.final_loss | type) == "number"' >/dev/null \
    || fail "the reward report is not that of the run: $out"
  expected=$(adapter_factors | jq -c '. + [{key: "reward.head", dtype: "F32", shape: [1, 64]}] | sort_by(.key)')
  [ "$(factors "$ROOT/reward/adapter.safetensors")" = "$expected" ] \
    || fail "the reward model holds $(factors "$ROOT/reward/adapter.safetensors"), not $expected"
  passed a_reward_run_writes_its_model_and_sidecar
}

# Six prompts, one group of two a step: under the length reward a group's
# reward is the number of tokens its completions drew, one or two each.
a_policy_run_writes_its_adapter_and_sidecar() {
  tune 0 grpo "$GRPO"
  written "$ROOT/grpo/adapter.safetensors" adapter "$MODEL"
  printf '%s' "$out" | jq -e '.report | .reward == "length" and .prompts == 6
    and .trained_prompts == 6 and .skipped_long == 0 and .group == 2 and .turns == 1
    and .user_model == null and .iterations == 1 and .steps == 6 and .beta == 0
    and .max_new_tokens == 2 and .temperature == 1 and .seed == 1
    and .trainable_tensors == 16 and .trainable_parameters == 1792
    and (.history | length) == 1 and .history[0].groups == 6 and .history[0].completions == 12
    and .history[0].mean_reward >= 1 and .history[0].mean_reward <= 2
    and ((.history[0].mean_reward - .history[0].mean_completion_tokens)
      | if . < 0 then -. else . end) < 0.0001' >/dev/null \
    || fail "the policy report is not that of the run: $out"
  [ "$(factors "$ROOT/grpo/adapter.safetensors")" = "$(adapter_factors)" ] \
    || fail "the policy adapter holds $(factors "$ROOT/grpo/adapter.safetensors")"
  passed a_policy_run_writes_its_adapter_and_sidecar
}

# Two decisions of two labelled questions each, every question rendered in
# one option order: four rows, one step each.
a_decision_run_writes_its_adapter_and_sidecar() {
  mkdir -p "$ROOT/spec"
  cp docs/examples/model/fixture.json "$ROOT/spec/"
  jq '.modelTokens += [{"content": "A"}, {"content": "B"}, {"content": "C"}]' \
    docs/examples/model/vocabulary.json >"$ROOT/spec/vocabulary.json"
  jq '.vocab_size += 3' docs/examples/model/config.json >"$ROOT/spec/config.json"
  run 0 model fixture create --from "$ROOT/spec/fixture.json" --output "$ROOT/lettered"
  jq -n '{state: "the sea is calm", questions: {
    weather: {type: "choice", instructions: "how is the sea ?", criteria: {calm: null, storm: null}},
    loud: {type: "noul", instructions: "is the sea loud ?"}}}
    | {examples: [(. + {answers: {weather: "calm", loud: false}}),
      (. + {state: "the sea is wild", answers: {weather: "storm", loud: true}})]}' >"$ROOT/decisions.json"
  OUTPUT="$ROOT/decide/adapter.safetensors"
  # shellcheck disable=SC2086
  run 0 tune decide --model "$ROOT/lettered" --examples "$ROOT/decisions.json" --output "$OUTPUT" \
    $(merged "$TRAIN" --max-sequence 256) --max-sequence 256 --permutations 1 --chat-template off
  written "$OUTPUT" adapter "$ROOT/lettered"
  printf '%s' "$out" | jq -e '.report | .examples == 2 and .questions == 4 and .rows == 4
    and .trained_rows == 4 and .skipped_long == 0 and .epochs == 1 and .steps == 4
    and .permutations == 1 and .batch == 1 and .trainable_tensors == 16
    and .trainable_parameters == 1792 and (.final_loss | type) == "number"' >/dev/null \
    || fail "the decision report is not that of the run: $out"
  [ "$(factors "$OUTPUT")" = "$(adapter_factors)" ] || fail "the decision adapter holds $(factors "$OUTPUT")"
  passed a_decision_run_writes_its_adapter_and_sidecar
}

a_reward_run_writes_its_model_and_sidecar
a_policy_run_writes_its_adapter_and_sidecar
a_decision_run_writes_its_adapter_and_sidecar

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
