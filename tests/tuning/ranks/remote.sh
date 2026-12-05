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
# The exchanges a server can refuse are driven against real servers: a
# rollout server where nothing listens (port 9, the IANA discard port), a
# `<program> serve` given another bearer than the run's, and the same server
# after another run pushed it its weights. An answer of another shape and a
# prompt with images are untested: tests/errors/untested.json lists them.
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
  said "Error: reading the token the rollout server takes weights with: the environment variable $TOKEN_VARIABLE that --weights-token-env names is not set, and the rollout server takes a step's weights only with its token; observed: --weights-token-env $TOKEN_VARIABLE: not set; fix: export $TOKEN_VARIABLE as the token the rollout server was started with"
  passed a_weights_token_that_is_not_set_is_refused
}

a_rollout_server_for_an_adapter_run_is_refused() {
  export "$TOKEN_VARIABLE=token-of-run-$$"
  # shellcheck disable=SC2086
  tune 2 grpo "$GRPO" $REMOTE
  said "Error: starting group-relative policy optimization with --rollout-server: the rollout server is pushed every step's weights as a checkpoint directory it loads, which a full-parameter run writes and an adapter run does not; observed: --rollout-server without --full; fix: add --full, or leave --rollout-server out to sample the adapters locally"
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

# Nothing listens at the rollout server: no answer, exit 69 (retrying can help).
a_rollout_server_that_does_not_answer_is_refused() {
  export "$TOKEN_VARIABLE=token-of-run-$$"
  # shellcheck disable=SC2086
  tune 69 grpo "$FULL_GRPO" --full --rollout-server "http://[::1]:9" --weights-token-env "$TOKEN_VARIABLE" --rollout-weights "$ROOT/remote/unanswered-weights" --output "$ROOT/remote/unanswered"
  # The holes are the HTTP client's kind and words for the connection it could not make.
  said "Error: sampling a rollout on the rollout server at http://[::1]:9/v1/$OWN_ID/sample: no answer came from the server; observed: transport error (" \
    "): " \
    "; fix: start \`$OWN_PROGRAM serve\` of the same model at http://[::1]:9/v1/$OWN_ID/sample"
  passed a_rollout_server_that_does_not_answer_is_refused
}

# The run pushes its weights with a bearer the server was not started with.
a_push_the_server_refuses_is_refused() {
  export "$TOKEN_VARIABLE=another-token-of-run-$$"
  # shellcheck disable=SC2086
  tune 1 grpo "$FULL_GRPO" --full --rollout-server "http://$SERVER" --weights-token-env "$TOKEN_VARIABLE" --rollout-weights "$ROOT/remote/refused-weights" --output "$ROOT/remote/refused"
  export "$TOKEN_VARIABLE=token-of-run-$$"
  # The body is the server's own refusal of the bearer, as it answers it.
  refusal=$(jq -cn --arg variable "$TOKEN_VARIABLE" '{error: {message: "replacing the served weights: the request'"'"'s Authorization header holds another bearer, and only the bearer in \($variable) may replace the served weights; observed: Authorization header holds another bearer; fix: send Authorization: Bearer with the value \($variable) held when the server started", type: "authentication_error"}}')
  said "Error: pushing the policy's weights to the rollout server at http://$SERVER/v1/$OWN_ID/weights: the server answered HTTP 401; observed: HTTP 401: $refusal; fix: give the address of a \`$OWN_PROGRAM serve\` that offers /v1/$OWN_ID/weights; a 401 or 403 means its --weights-token-env token is not the one this run sends"
  passed a_push_the_server_refuses_is_refused
}

# Another run already pushed this server its weights: the version this run
# sends first is not above the one the server holds.
a_server_another_run_pushed_is_refused() {
  # shellcheck disable=SC2086
  tune 1 grpo "$FULL_GRPO" --full --rollout-server "http://$SERVER" --weights-token-env "$TOKEN_VARIABLE" --rollout-weights "$ROOT/remote/second-weights" --output "$ROOT/remote/second"
  said "another run pushes to the same server"
  said "cause: $OWN_ID.tune.remote.remote-version"
  passed a_server_another_run_pushed_is_refused
}

a_weights_token_that_is_not_set_is_refused
a_rollout_server_that_does_not_answer_is_refused
a_rollout_server_for_an_adapter_run_is_refused

# shellcheck disable=SC2086
isolated_exec "$BIN" serve --model "$MODEL" $SERVED --weights-token-env "$TOKEN_VARIABLE" >"$ROOT/serve.out" 2>"$ROOT/serve.err" &
SERVE_PID=$!
trap 'kill "$SERVE_PID" 2>/dev/null' EXIT
# The server says where it serves once it listens; a server that exits
# before saying so has failed, and its output says why.
until grep -q "serving " "$ROOT/serve.err"; do
  kill -0 "$SERVE_PID" 2>/dev/null || fail "the server exited before it listened: $(cat "$ROOT/serve.err")"
  sleep 1
done

a_push_the_server_refuses_is_refused
policy_optimization_samples_through_a_rollout_server
a_server_another_run_pushed_is_refused
a_full_run_reads_its_reference_from_a_server

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
