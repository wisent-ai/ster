#!/bin/sh
# Real test of the servers a policy run reads (`<program>.tune.remote`), through
# the built binary on the four-layer fixture.
#
#   * a full-parameter policy run samples every rollout through a `<program>
#     serve` of the same model and, with its bearer, pushes it the
#     policy's weights before every step's rollouts but the first;
#   * the same run measuring its KL against a reference server;
#   * a bearer variable left unset, and a rollout server for an adapter
#     run, are refused before a model is read.
#
# The exchanges a server can refuse (no answer, an HTTP refusal, an answer
# of another shape, another run's version, a prompt with images) are
# untested: tests/errors/untested.json lists them.
#
# Usage: tests/tuning/ranks/remote.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=remote
. "$(dirname "$0")/../harness.sh"

FULL_GRPO="--model $MODEL --prompts $ROOT/prompts.json --output $ROOT/remote/grpo --reward length --group 2 --turns 1 --rollout-batch 2 --kv-block-tokens 8 --kv-blocks 32 --iterations 1 --beta 0 --learning-rate 0.0001 --accumulation 2 --warmup-steps 0 --max-new-tokens 2 --temperature 1 --top-p 1 --max-sequence 64 --seed 1"
TOKEN_VARIABLE="${OWN_PREFIX}REMOTE_TEST_TOKEN"
# A port of this run's own among the dynamic ones, so two runs do not meet.
PORT=$((49152 + $$ % 16000))
SERVED="--listen [::1]:$PORT --batch-rows 2 --kv-block-tokens 8 --kv-blocks 32 --max-new-tokens 2 --temperature 1 --seed 1 --max-body-bytes 1048576"
SERVER=[::1]:$PORT
REMOTE="--rollout-server http://$SERVER --weights-token-env $TOKEN_VARIABLE --rollout-weights $ROOT/remote/weights"

a_weights_token_that_is_not_set_is_refused() {
  unset "$TOKEN_VARIABLE"
  # shellcheck disable=SC2086
  tune 2 grpo "$FULL_GRPO" --full $REMOTE
  said "the environment variable $TOKEN_VARIABLE that --weights-token-env names is not set"
  unsaid "finding model"
  passed a_weights_token_that_is_not_set_is_refused
}

a_rollout_server_for_an_adapter_run_is_refused() {
  export "$TOKEN_VARIABLE=token-of-run-$$"
  # shellcheck disable=SC2086
  tune 2 grpo "$GRPO" $REMOTE
  said "observed: --rollout-server without --full"
  unsaid "finding model"
  passed a_rollout_server_for_an_adapter_run_is_refused
}

policy_optimization_samples_through_a_rollout_server() {
  # shellcheck disable=SC2086
  tune 0 grpo "$FULL_GRPO" --full $REMOTE
  [ -e "$ROOT/remote/grpo/model.safetensors" ] || fail "the run wrote no checkpoint directory"
  ls "$ROOT/remote/weights" | grep -q '^version-' || fail "rank 0 pushed the rollout server no weights"
  grep -q "serving .* as policy version" "$ROOT/serve.err" || fail "the server took no weights: $(cat "$ROOT/serve.err")"
  passed policy_optimization_samples_through_a_rollout_server
}

a_full_run_reads_its_reference_from_a_server() {
  # shellcheck disable=SC2086
  tune 0 grpo "$FULL_GRPO" --full --beta 0.1 --reference "http://$SERVER" --output "$ROOT/remote/referenced"
  [ -e "$ROOT/remote/referenced/model.safetensors" ] || fail "the run wrote no checkpoint directory"
  passed a_full_run_reads_its_reference_from_a_server
}

a_weights_token_that_is_not_set_is_refused
a_rollout_server_for_an_adapter_run_is_refused

# shellcheck disable=SC2086
"$BIN" serve --model "$MODEL" $SERVED --weights-token-env "$TOKEN_VARIABLE" >"$ROOT/serve.out" 2>"$ROOT/serve.err" &
SERVE_PID=$!
trap 'kill "$SERVE_PID" 2>/dev/null' EXIT
# The server says where it serves once it listens; a server that exits
# before saying so has failed, and its output says why.
until grep -q "serving " "$ROOT/serve.err"; do
  kill -0 "$SERVE_PID" 2>/dev/null || fail "the server exited before it listened: $(cat "$ROOT/serve.err")"
  sleep 1
done

policy_optimization_samples_through_a_rollout_server
a_full_run_reads_its_reference_from_a_server

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
