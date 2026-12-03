#!/bin/sh
# Real test of splitting a full-parameter run across tensor-parallel ranks
# and sharding it across data-parallel ranks (`<program>.tune.parallel`),
# through the built binary on the four-layer fixture.
#
#   * two tensor-parallel ranks, and two data-parallel ranks sharding their
#     projections, each train every base weight and rank 0 writes one
#     checkpoint directory --model takes, whole;
#   * a world the split does not divide, ranks started with different
#     splits, and a split of an adapter run are refused before a model is
#     read;
#   * a family whose projections are fused, and heads the split does not
#     divide, are refused before a weight is read;
#   * sharded policy optimization without a rollout server, and split
#     policy optimization against an outside environment, are refused.
#
# No test holds the same runs to a single process within a tolerance yet.
#
# Usage: tests/tuning/ranks/parallel.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=parallel
. "$(dirname "$0")/../harness.sh"

FULL_TRAIN="--epochs 1 --learning-rate 0.0001 --accumulation 2 --warmup-steps 0 --max-sequence 64 --batch-size 1 --seed 1"
FULL="--model $MODEL --examples $ROOT/examples.json --output $ROOT/parallel/sft $FULL_TRAIN"
FULL_GRPO="--model $MODEL --prompts $ROOT/prompts.json --output $ROOT/parallel/grpo --reward length --group 2 --turns 1 --rollout-batch 2 --kv-block-tokens 8 --kv-blocks 32 --iterations 1 --beta 0 --learning-rate 0.0001 --accumulation 1 --warmup-steps 0 --max-new-tokens 2 --temperature 1 --top-p 1 --max-sequence 64 --seed 1"
PORT=$((20000 + $$ % 20000))

# pair EXPECTED COMMAND DEFAULTS [FLAG VALUE]...: COMMAND on two ranks met at
# a port of their own, rank 1 in the background with every flag rank 0 is
# given; rank 0's status required to be EXPECTED, rank 1's left in $second
# and its standard error in $ROOT/rank1.err.
pair() {
  expected=$1
  command=$2
  defaults=$3
  shift 3
  PORT=$((PORT + 1))
  ranks="--world-size 2 --rendezvous [::1]:$PORT --rank-timeout 60"
  # shellcheck disable=SC2046,SC2086
  "$BIN" tune "$command" $(merged "$defaults" "$@") "$@" $ranks --world-rank 1 >"$ROOT/rank1.out" 2>"$ROOT/rank1.err" </dev/null &
  rank1=$!
  # shellcheck disable=SC2086
  tune "$expected" "$command" "$defaults" "$@" $ranks --world-rank 0
  set +e  # failure: the second rank's exit status is what the caller checks: wait's status is kept in second just below
  wait "$rank1"
  second=$?
  set -e
}

two_tensor_parallel_ranks_train_every_base_weight() {
  pair 0 sft "$FULL" --output "$ROOT/parallel/split" --full --tensor-parallel 2
  [ "$second" -eq 0 ] || fail "rank 1 exited $second: $(cat "$ROOT/rank1.err")"
  [ -e "$ROOT/parallel/split/model.safetensors" ] || fail "rank 0 wrote no checkpoint directory"
  run 0 tune evaluate --model "$ROOT/parallel/split" --examples "$ROOT/examples.json" --max-sequence 64 --batch-size 1
  passed two_tensor_parallel_ranks_train_every_base_weight
}

two_ranks_sharding_their_projections_train_every_base_weight() {
  pair 0 sft "$FULL" --output "$ROOT/parallel/sharded" --full --shard-parameters \
    --checkpoint "$ROOT/parallel/sharded-checkpoints" --checkpoint-every 1 --sharded-checkpoint
  [ "$second" -eq 0 ] || fail "rank 1 exited $second: $(cat "$ROOT/rank1.err")"
  [ -e "$ROOT/parallel/sharded/model.safetensors" ] || fail "rank 0 wrote no checkpoint directory"
  latest=$(cat "$ROOT/parallel/sharded-checkpoints/latest")
  for file in manifest.json state.json rank-0.safetensors rank-1.safetensors; do
    [ -e "$ROOT/parallel/sharded-checkpoints/$latest/$file" ] || fail "the sharded checkpoint holds no $file"
  done
  passed two_ranks_sharding_their_projections_train_every_base_weight
}

a_world_that_is_no_multiple_of_the_split_is_refused() {
  tune 2 sft "$FULL" --full --tensor-parallel 2 --world-size 3 --world-rank 0 --rendezvous "[::1]:$PORT" --rank-timeout 5
  said "--world-size 3 is not a multiple of --tensor-parallel 2"
  unsaid "joined the rings"
  passed a_world_that_is_no_multiple_of_the_split_is_refused
}

ranks_that_disagree_on_the_split_are_refused() {
  PORT=$((PORT + 1))
  ranks="--world-size 2 --rendezvous [::1]:$PORT --rank-timeout 30"
  # shellcheck disable=SC2046,SC2086
  "$BIN" tune sft $(merged "$FULL") --full $ranks --world-rank 1 >"$ROOT/rank1.out" 2>"$ROOT/rank1.err" </dev/null &
  rank1=$!
  # shellcheck disable=SC2086
  tune 2 sft "$FULL" --full --tensor-parallel 2 $ranks --world-rank 0
  set +e  # failure: rank 1 is refused here as rank 0 is; what this case checks is the refusal said below, not rank 1's exit
  wait "$rank1"
  set -e
  said "rank 1 splits every projection across 1 tensor-parallel ranks and rank 0 across 2"
  passed ranks_that_disagree_on_the_split_are_refused
}

a_split_without_full_is_refused() {
  tune 2 sft "$SFT" --tensor-parallel 2 --world-size 2 --world-rank 0 --rendezvous "[::1]:$PORT" --rank-timeout 5
  said "--tensor-parallel splits or shards the base weights a full-parameter run trains, and this run trains adapters"
  unsaid "joined the rings"
  passed a_split_without_full_is_refused
}

a_decoder_the_split_cannot_divide_is_refused() {
  # The fixture's config declared as Phi-3's, whose query, key and value
  # are one fused tensor: refused from the config, before a weight is read.
  cp -R "$MODEL" "$ROOT/fused"
  sed 's/"model_type": "llama"/"model_type": "phi3"/' "$MODEL/config.json" >"$ROOT/fused/config.json"
  pair 1 sft "$FULL" --model "$ROOT/fused" --full --tensor-parallel 2
  said "has fused query, key and value projections"
  passed a_decoder_the_split_cannot_divide_is_refused
}

a_split_that_does_not_divide_the_heads_is_refused() {
  cp -R "$MODEL" "$ROOT/one-head"
  sed 's/"num_key_value_heads": 2/"num_key_value_heads": 1/' "$MODEL/config.json" >"$ROOT/one-head/config.json"
  pair 1 sft "$FULL" --model "$ROOT/one-head" --full --tensor-parallel 2
  said "the key-value heads is 1, which 2 ranks cannot share in equal whole parts"
  passed a_split_that_does_not_divide_the_heads_is_refused
}

sharded_policy_optimization_without_a_rollout_server_is_refused() {
  pair 2 grpo "$FULL_GRPO" --full --shard-parameters
  said "observed: --shard-parameters without --rollout-server"
  passed sharded_policy_optimization_without_a_rollout_server_is_refused
}

tensor_parallel_policy_optimization_against_an_outside_service_is_refused() {
  pair 2 grpo "$FULL_GRPO" --full --tensor-parallel 2 --environment "http://[::1]:9/environment"
  said "with rewards from an environment"
  passed tensor_parallel_policy_optimization_against_an_outside_service_is_refused
}

two_tensor_parallel_ranks_train_every_base_weight
two_ranks_sharding_their_projections_train_every_base_weight
a_world_that_is_no_multiple_of_the_split_is_refused
ranks_that_disagree_on_the_split_are_refused
a_split_without_full_is_refused
a_decoder_the_split_cannot_divide_is_refused
a_split_that_does_not_divide_the_heads_is_refused
sharded_policy_optimization_without_a_rollout_server_is_refused
tensor_parallel_policy_optimization_against_an_outside_service_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
