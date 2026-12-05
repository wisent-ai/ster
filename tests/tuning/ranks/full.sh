#!/bin/sh
# Real test of full-parameter training (`<program>.tune.full`), through the
# built binary on the four-layer fixture.
#
#   * `--full` trains every base weight and writes a checkpoint directory
#     `--model` takes, alone and shared by two ranks whose moments are
#     sharded;
#   * a full run at half precision is refused before anything is read;
#   * a full policy run with a KL term is refused before anything is read.
#
# Usage: tests/tuning/ranks/full.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=full
. "$(dirname "$0")/../harness.sh"

FULL_TRAIN="--epochs 1 --learning-rate 0.0001 --accumulation 1 --warmup-steps 0 --max-sequence 64 --batch-size 1 --seed 1"
FULL="--model $MODEL --examples $ROOT/examples.json --output $ROOT/full/sft $FULL_TRAIN"
FULL_GRPO="--model $MODEL --prompts $ROOT/prompts.json --output $ROOT/full/grpo --reward length --group 2 --turns 1 --rollout-batch 2 --kv-block-tokens 8 --kv-blocks 32 --iterations 1 --beta 0 --learning-rate 0.0001 --accumulation 1 --warmup-steps 0 --max-new-tokens 2 --temperature 1 --top-p 1 --max-sequence 64 --seed 1"
PORT=$((20000 + $$ % 20000))

a_full_run_trains_every_base_weight() {
  tune 0 sft "$FULL" --full
  for file in model.safetensors config.json; do
    [ -e "$ROOT/full/sft/$file" ] || fail "a full run wrote no $file"
  done
  case "$out" in *'"full": true'* | *'"full":true'*) ;; *) fail "the report does not say the run was full: $out" ;; esac
  # Read back: the written checkpoint is one --model takes.
  run 0 tune evaluate --model "$ROOT/full/sft" --examples "$ROOT/examples.json" --max-sequence 64 --batch-size 1
  passed a_full_run_trains_every_base_weight
}

two_ranks_train_every_base_weight_with_sharded_moments() {
  address="[::1]:$PORT"
  ranks="--world-size 2 --rendezvous $address --rank-timeout 60 --checkpoint $ROOT/full/sharded-checkpoints --checkpoint-every 1"
  # shellcheck disable=SC2046,SC2086
  isolated "$BIN" tune sft $(merged "$FULL" --output "$ROOT/full/sharded1") --output "$ROOT/full/sharded1" --full $ranks --world-rank 1 >"$ROOT/sharded1.out" 2>"$ROOT/sharded1.err" </dev/null &
  rank1=$!
  # shellcheck disable=SC2086
  tune 0 sft "$FULL" --output "$ROOT/full/sharded" --full $ranks --world-rank 0
  set +e  # failure: the rank's exit status is what this case checks: wait's status is kept in status just below
  wait "$rank1"
  status=$?
  set -e
  [ "$status" -eq 0 ] || fail "rank 1 exited $status: $(cat "$ROOT/sharded1.err")"
  [ -e "$ROOT/full/sharded/model.safetensors" ] || fail "rank 0 wrote no checkpoint directory"
  [ ! -e "$ROOT/full/sharded1" ] || fail "rank 1 wrote a checkpoint directory"
  [ -e "$ROOT/full/sharded-checkpoints/latest" ] || fail "rank 0 wrote no checkpoint of the run"
  passed two_ranks_train_every_base_weight_with_sharded_moments
}

a_full_run_in_half_precision_is_refused() {
  tune 2 sft "$FULL" --full --precision f16
  said "Error: starting a full-parameter run of supervised fine-tuning: --full trains the base weights themselves, and a weight held at f16 rounds away an update below its own ulp, so every base weight is held and stepped in f32; observed: --full --precision f16; fix: leave --precision at f32 with --full, or train adapters (drop --full) at f16"
  passed a_full_run_in_half_precision_is_refused
}

a_full_policy_run_with_a_kl_term_is_refused() {
  tune 2 grpo "$FULL_GRPO" --full --beta 0.1
  said "Error: starting a full-parameter run of group-relative policy optimization: the KL term is measured against a frozen reference, and --full trains the base weights the reference otherwise is, so without a reference of its own the reference would move with the policy and the term would be zero; observed: --full --beta 0.1 without --reference; fix: give --reference local (a frozen copy of the base, split and sharded as the policy is) or --reference URL (a \`$OWN_PROGRAM serve\` of the base model), or give --beta 0"
  passed a_full_policy_run_with_a_kl_term_is_refused
}

a_full_run_trains_every_base_weight
two_ranks_train_every_base_weight_with_sharded_moments
a_full_run_in_half_precision_is_refused
a_full_policy_run_with_a_kl_term_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
