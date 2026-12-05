#!/usr/bin/env bash
# Real test of the `hy_v4` family (Tencent's HY V4) through the built binary,
# on the tiny random checkpoint `hf-tiny-v2/tiny-random-HYV4ForCausalLM`
# downloaded from the Hub.
#
# That checkpoint is written by Transformers under the names its own writer
# produces (`hc_pre.hc_attn_layer.hc_fn`, `mlp.linear_gate`,
# `learnable_sink_param`), so a load reads every tensor through the `hy_v4`
# renames; its two layers hold one full indexer and one shared one, a dense
# feed-forward and a routed one, latent attention with sinks and the output
# gate, and four independent hyper-connected streams. Its `index_topk` is
# eight keys, so the indexer chooses keys on every step that sees more than
# eight of them and keeps them all otherwise.
#
# It checks that greedy decoding answers, that the batch path answers the
# same, that the model still answers with its hyper-connections turned off
# (`enable_ihc: false`, one plain residual stream), and that a `gating_type`
# the product does not implement is refused with its whole sentence
# (src/failures/model/config.rs, src/runtime/load/family/sparse/hy_v4.rs). Every
# command, whether it was accepted, and its answer go to the run's report.txt; a
# failed check stops the run (set -e) after naming itself there.
#
# Usage: BINARY=.build/kompilator/debug/<program> the product's `TEST_MAX_NEW_TOKENS` variable=<n> the product's `TEST_SEED` variable=<n> tests/models/families/hy_v4.sh
set -eu
cd "$(dirname "$0")/../../.."
. tests/support/names.sh
BIN=${BINARY:?set BINARY to the ${OWN_ID} binary under test, e.g. BINARY=.build/kompilator/debug/${OWN_ID}}
RUN="$(date -u +%Y%m%dT%H%M%SZ)-$$"
ROOT="$PWD/target/real-tests/models/hy_v4-$RUN"
REPORT="$ROOT/report.txt"
mkdir -p "$ROOT"
echo "revision: $(git --no-optional-locks rev-parse HEAD)$(git --no-optional-locks diff --quiet || echo ' (dirty)')" >"$REPORT"
echo "binary: $BIN" >>"$REPORT"
# The binary runs under this run's own home, temporary folder and Hub cache, never the
# operator's (tests/support/isolated.sh).
. tests/support/isolated.sh
export HF_HOME="$ROOT/home/huggingface"

fail() {
  echo "FAIL: $1" | tee -a "$REPORT" >/dev/stderr
  false
}
# run accepted|refused ARGS...: the command must end the way named. Its standard
# output is $out, its standard error, the wait lines aside, $err.
run() {
  expected=$1
  shift
  if isolated "$BIN" "$@" >"$ROOT/output" 2>"$ROOT/stderr" </dev/null; then outcome=accepted; else outcome=refused; fi
  out=$(cat "$ROOT/output")
  err=$(unwaited <"$ROOT/stderr")
  printf '$ '"${OWN_ID}"' %s\noutcome: %s\noutput: %s\nstderr: %s\n\n' "$*" "$outcome" "$out" "$err" >>"$REPORT"
  [ "$outcome" = "$expected" ] || fail "$* was $outcome, expected $expected: $out $err"
}
check() {
  [ "$2" = "$3" ] || fail "$1: got '$2', expected '$3'"
  echo "ok: $1 = $2" >>"$REPORT"
}
passed() { echo "ok: $1" >>"$REPORT"; }

MODEL=hf-tiny-v2/tiny-random-HYV4ForCausalLM
PROMPTS=docs/examples/prompts.json
FIRST=$(jq -r '.prompts | first' "$PROMPTS")
# The token budget and seed are the experiment's, stated by the caller.
TOKENS=$(required_own TEST_MAX_NEW_TOKENS "the experiment token budget") || exit 1
SEED=$(required_own TEST_SEED "the experiment seed") || exit 1
# Greedy decoding, so two paths can be compared: zero temperature is the
# native argmax boundary, https://<program>.wisent.com/docs/cli/generate
SETTINGS=(--max-new-tokens "$TOKENS" --temperature 0 --seed "$SEED" --chat-template off)
# The settings refusal of a variant the decoder does not implement
# (SETTINGS_UNIMPLEMENTED, src/failures/model/config.rs), around what its site says.
UNIMPLEMENTED="reading the decoder's settings from the checkpoint's config: the config states a variant of a setting (an activation, a norm, a router score, a rotation, a layer kind) that $OWN_NAME's decoder for its family does not implement, so the decoder would compute another model than the weights were trained as"
UNIMPLEMENTED_FIX="load a checkpoint of a variant $OWN_NAME implements for the family (docs/guide/models/families/decoders.md lists the families $OWN_NAME runs); \`$OWN_PROGRAM support report --description \"…\"\` asks $OWN_NAME's maintainers for this one"

# A local copy of the downloaded checkpoint whose config is rewritten per case.
copy() {
  snapshot=
  for dir in "$HF_HOME"/hub/models--hf-tiny-v2--tiny-random-HYV4ForCausalLM/snapshots/*/; do
    snapshot=$dir
  done
  [ -f "$snapshot/config.json" ] || fail "the Hub download left no config.json under $snapshot"
  dir="$ROOT/$1"
  mkdir -p "$dir"
  for file in model.safetensors tokenizer.json tokenizer_config.json generation_config.json; do
    ln -s "$snapshot/$file" "$dir/$file"
  done
  jq "$2" "$snapshot/config.json" >"$dir/config.json"
  echo "$dir"
}

greedy_decoding_answers() {
  run accepted generate --model "$MODEL" --prompt "$FIRST" "${SETTINGS[@]}"
  SINGLE=$out
  passed greedy_decoding_answers
}

the_batch_answer_is_the_single_prompt_answer() {
  answers="$ROOT/answers.json"
  run accepted generate --model "$MODEL" --prompts "$PROMPTS" --output "$answers" "${SETTINGS[@]}"
  check "the batch answer is the single-prompt answer" "$(jq -r 'first | .model_output' "$answers")" "$SINGLE"
  passed the_batch_answer_is_the_single_prompt_answer
}

the_model_answers_with_its_hyper_connections_off() {
  plain=$(copy plain-residual '.enable_ihc = false')
  run accepted generate --model "$plain" --prompt "$FIRST" "${SETTINGS[@]}"
  passed the_model_answers_with_its_hyper_connections_off
}

a_gating_type_not_implemented_is_refused() {
  headwise=$(copy headwise-gate '.gating_type = "headwise"')
  run refused generate --model "$headwise" --prompt "$FIRST" "${SETTINGS[@]}"
  check "a refused run prints no answer" "$out" ""
  check "the refusal" "$err" "Error: $UNIMPLEMENTED; observed: $headwise/config.json declares gating_type Some(\"headwise\"); $OWN_NAME implements HY-V4's elementwise output gate; the config states gating_type: \"headwise\"; fix: $UNIMPLEMENTED_FIX"
  passed a_gating_type_not_implemented_is_refused
}

greedy_decoding_answers
the_batch_answer_is_the_single_prompt_answer
the_model_answers_with_its_hyper_connections_off
a_gating_type_not_implemented_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
