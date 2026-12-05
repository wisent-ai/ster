#!/bin/sh
# Real test of how attaching a trained artifact at load fails
# (`<program>.model.load`), through the built binary.
#
# `<program> model fixture create` writes a real Llama checkpoint; `<program> tune sft`
# and `<program> tune reward` train a generation adapter and a reward model on it
# for one epoch. `<program> generate --adapter` is then refused a reward model, an
# adapter trained for another checkpoint, and an adapter whose checkpoint was
# rewritten at another width, each with its whole declared sentence
# (src/failures/model/weights/mod.rs) and exit 1; the adapter on its own checkpoint
# loads and answers first.
#
# Every command, its exit status and output go to the run's report.txt.
#
# Usage: tests/models/loading/adapter.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
set -eu
cd "$(dirname "$0")/../../.."
. tests/support/names.sh
BIN=${BINARY:-.build/kompilator/debug/${OWN_ID}}
case "$BIN" in /*) ;; *) BIN="$PWD/$BIN" ;; esac
RUN="$(date -u +%Y%m%dT%H%M%SZ)-$$"
ROOT="$PWD/target/real-tests/models/adapter-$RUN"
mkdir -p "$ROOT"
ROOT=$(cd "$ROOT" && pwd -P)
REPORT="$ROOT/report.txt"
echo "revision: $(git --no-optional-locks rev-parse HEAD)$(git --no-optional-locks diff --quiet || echo ' (dirty)')" >"$REPORT"
echo "binary: $BIN" >>"$REPORT"
# The binary runs under this run's own home and temporary folder, never the operator's
# (tests/support/isolated.sh); its Hugging Face cache lies inside that home.
. tests/support/isolated.sh
export HF_HOME="$ROOT/home/huggingface"
TRAIN="--rank 2 --alpha 4 --epochs 1 --learning-rate 0.001 --accumulation 1 --warmup-steps 0 --max-sequence 32 --batch-size 1 --seed 1"

fail() {
  echo "FAIL: $*" | tee -a "$REPORT" >&2
  exit 1  # https://pubs.opengroup.org/onlinepubs/9799919799/functions/exit.html
}
step() {
  isolated "$BIN" "$@" >>"$REPORT" 2>&1 </dev/null || fail "${OWN_ID} $* did not complete"
}
generate() {
  expected=$1
  shift
  set +e
  out=$(isolated "$BIN" generate "$@" --prompt "describe the sea ." --max-new-tokens 1 \
    --temperature 0 --seed 1 2>"$ROOT/stderr" </dev/null)
  status=$?
  set -e
  err=$(unwaited <"$ROOT/stderr")
  printf '$ '"${OWN_ID}"' generate %s\nexit: %s\nstdout: %s\nstderr: %s\n\n' "$*" "$status" "$out" "$err" >>"$REPORT"
  [ "$status" -eq "$expected" ] || fail "${OWN_ID} generate $* exited $status, expected $expected: $err"
}
# said SENTENCE: the last command's standard error is the whole SENTENCE.
said() {
  holed "$err" "$1" || fail "expected the refusal '$1', got: $err"
}
passed() { echo "ok: $1" >>"$REPORT"; }
# fixture NAME JQ: a fixture checkpoint at $ROOT/NAME, its config the
# example's through JQ.
fixture() {
  jq "$2" docs/examples/model/config.json >"$ROOT/config.json"
  step model fixture create --from "$ROOT/fixture.json" --output "$ROOT/$1"
}

cp docs/examples/model/fixture.json docs/examples/model/vocabulary.json "$ROOT/"
# Setup: the checkpoint the artifacts are trained on, and another one of its shape.
fixture base .
fixture other .
# Setup: a generation adapter trained on base.
# shellcheck disable=SC2086
step tune sft --model "$ROOT/base" --examples docs/examples/tuning/examples.json \
  --output "$ROOT/sft.lora.safetensors" $TRAIN
# Setup: a reward model trained on base.
# shellcheck disable=SC2086
step tune reward --model "$ROOT/base" --pairs docs/examples/pairs.json \
  --output "$ROOT/reward.lora.safetensors" $TRAIN

the_adapter_loads_on_the_checkpoint_it_was_trained_for() {
  generate 0 --model "$ROOT/base" --adapter "$ROOT/sft.lora.safetensors"
  passed the_adapter_loads_on_the_checkpoint_it_was_trained_for
}

a_reward_model_given_as_a_generation_adapter_is_refused() {
  generate 1 --model "$ROOT/base" --adapter "$ROOT/reward.lora.safetensors"
  said "Error: attaching artifact $ROOT/reward.lora.safetensors to $ROOT/base: adapter artifact is a reward model, not a generation adapter; observed: kind: reward; fix: attach a generation adapter artifact here: \`$OWN_PROGRAM tune inspect $ROOT/reward.lora.safetensors\` prints an artifact's kind"
  passed a_reward_model_given_as_a_generation_adapter_is_refused
}

an_adapter_for_another_model_is_refused() {
  generate 1 --model "$ROOT/other" --adapter "$ROOT/sft.lora.safetensors"
  said "Error: attaching artifact $ROOT/sft.lora.safetensors to \"$ROOT/other\": adapter was trained for model \"$ROOT/base\", current model is \"$ROOT/other\"; observed: trained for: \"$ROOT/base\"; fix: load the model the artifact was trained for with --model \"$ROOT/base\", or train an artifact for \"$ROOT/other\""
  passed an_adapter_for_another_model_is_refused
}

an_adapter_of_another_width_is_refused() {
  rm -r "$ROOT/base"
  # Setup: base written again at half the width.
  fixture base '.hidden_size = 32 | .intermediate_size = 64 | .head_dim = 8'
  generate 1 --model "$ROOT/base" --adapter "$ROOT/sft.lora.safetensors"
  said "Error: attaching artifact $ROOT/sft.lora.safetensors to $ROOT/base: adapter width 64 does not match model width 32; observed: hidden_size: 32; fix: train an artifact for $ROOT/base; an artifact attaches only to the width it was trained at"
  passed an_adapter_of_another_width_is_refused
}

the_adapter_loads_on_the_checkpoint_it_was_trained_for
a_reward_model_given_as_a_generation_adapter_is_refused
an_adapter_for_another_model_is_refused
an_adapter_of_another_width_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
