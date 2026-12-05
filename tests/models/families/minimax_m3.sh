#!/usr/bin/env bash
# Real test of the `minimax_m3_vl_text` family (MiniMax-M3's text decoder,
# inside `minimax_m3_vl`) through the built binary, on a local copy of a
# MiniMax-M3 checkpoint named by MINIMAX_M3_CHECKPOINT: the gated fixture
# `shagunsd/tiny-random-MiniMaxM3SparseForConditionalGeneration` (random
# F32 weights, access granted on request) or the released
# `MiniMaxAI/MiniMax-M3` where it fits.
#
# Every feed-forward is SwiGLU-OAI, every norm Gemma's, and the layers
# `sparse_attention_config.sparse_attention_freq` marks run MiniMax Sparse
# Attention: a block indexer keeps each key-value group's best key blocks.
#
# It checks that greedy decoding answers, that the batch path answers the
# same, that a prompt longer than the blocks a query keeps (so the indexer
# hides keys) still answers, and that a config the product does not implement is
# refused with its whole sentence (src/failures/model/config.rs,
# src/runtime/load/family/custom/minimax_m3*): another `hidden_act`, another block
# score than `max`, and index heads that are not one per key-value head. Every
# command, whether it was accepted, and its answer go to the run's report.txt; a
# failed check stops the run (set -e) after naming itself there.
#
# Usage: BINARY=.build/kompilator/release/<program> MINIMAX_M3_CHECKPOINT=/path/to/checkpoint the product's `TEST_MAX_NEW_TOKENS` variable=<n> the product's `TEST_SEED` variable=<n> tests/models/families/minimax_m3.sh
set -eu
cd "$(dirname "$0")/../../.."
. tests/support/names.sh
BIN=${BINARY:?set BINARY to the ${OWN_ID} binary under test, e.g. BINARY=.build/kompilator/release/${OWN_ID}}
CHECKPOINT=${MINIMAX_M3_CHECKPOINT:?set MINIMAX_M3_CHECKPOINT to a local copy of a MiniMax-M3 checkpoint}
RUN="$(date -u +%Y%m%dT%H%M%SZ)-$$"
ROOT="$PWD/target/real-tests/models/minimax_m3-$RUN"
REPORT="$ROOT/report.txt"
mkdir -p "$ROOT"
echo "revision: $(git --no-optional-locks rev-parse HEAD)$(git --no-optional-locks diff --quiet || echo ' (dirty)')" >"$REPORT"
echo "binary: $BIN" >>"$REPORT"
echo "checkpoint: $CHECKPOINT" >>"$REPORT"
# The binary runs under this run's own home and temporary folder, never the operator's
# (tests/support/isolated.sh); the checkpoint is a local directory, so no Hub cache is
# read.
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
# refused_with PART...: the refused run printed no answer, and its standard error is
# the whole refusal: the one PART, or the PARTs with the program's reading of the
# config's keys between them (holed, tests/support/isolated.sh).
refused_with() {
  check "a refused run prints no answer" "$out" ""
  holed "$err" "$@" || fail "expected the refusal '$*', got: $err"
  echo "ok: refused with: $*" >>"$REPORT"
}
passed() { echo "ok: $1" >>"$REPORT"; }

[ -f "$CHECKPOINT/config.json" ] || fail "$CHECKPOINT holds no config.json"
PROMPTS=docs/examples/prompts.json
FIRST=$(jq -r '.prompts | first' "$PROMPTS")
# The token budget and seed are the experiment's, stated by the caller.
TOKENS=$(required_own TEST_MAX_NEW_TOKENS "the experiment token budget") || exit 1
SEED=$(required_own TEST_SEED "the experiment seed") || exit 1
# Greedy decoding, so two paths can be compared: zero temperature is the
# native argmax boundary, https://<program>.wisent.com/docs/cli/generate
SETTINGS=(--max-new-tokens "$TOKENS" --temperature 0 --seed "$SEED" --chat-template off)
# The settings refusals' failed step, causes and fixes (src/failures/model/config.rs),
# around what each site says.
SETTINGS_STEP="reading the decoder's settings from the checkpoint's config"
UNIMPLEMENTED="the config states a variant of a setting (an activation, a norm, a router score, a rotation, a layer kind) that $OWN_NAME's decoder for its family does not implement, so the decoder would compute another model than the weights were trained as"
UNIMPLEMENTED_FIX="load a checkpoint of a variant $OWN_NAME implements for the family (docs/guide/models/families/decoders.md lists the families $OWN_NAME runs); \`$OWN_PROGRAM support report --description \"…\"\` asks $OWN_NAME's maintainers for this one"
CONTRADICTORY="two settings of the config disagree (a per-layer list of another length than the layers, heads a group count does not divide, widths that do not fit one another), so no decoder can be built that follows both"
CONTRADICTORY_FIX="correct the key the observed sentence names to the value the checkpoint's publisher states: the weights' shapes show which of the two settings is right"

# A copy of the checkpoint whose config is rewritten per case; every other
# file is a link to the original.
copy() {
  dir="$ROOT/$1"
  mkdir -p "$dir"
  for file in "$CHECKPOINT"/*; do
    [ "$(basename "$file")" = config.json ] || ln -s "$file" "$dir/$(basename "$file")"
  done
  jq "$2" "$CHECKPOINT/config.json" >"$dir/config.json"
  echo "$dir"
}

greedy_decoding_answers() {
  run accepted generate --model "$CHECKPOINT" --prompt "$FIRST" "${SETTINGS[@]}"
  SINGLE=$out
  passed greedy_decoding_answers
}

the_batch_answer_is_the_single_prompt_answer() {
  answers="$ROOT/answers.json"
  run accepted generate --model "$CHECKPOINT" --prompts "$PROMPTS" --output "$answers" "${SETTINGS[@]}"
  check "the batch answer is the single-prompt answer" "$(jq -r 'first | .model_output' "$answers")" "$SINGLE"
  passed the_batch_answer_is_the_single_prompt_answer
}

# The first prompt repeated once per key a query's kept blocks hold, so the
# prompt alone holds more blocks than a query keeps and the indexer hides
# some on every sparse layer.
a_prompt_longer_than_the_kept_blocks_answers() {
  long=$(jq -r --arg first "$FIRST" '.text_config.sparse_attention_config
    | [range(.sparse_topk_blocks * .sparse_block_size)] | map($first) | join(" ")' "$CHECKPOINT/config.json")
  run accepted generate --model "$CHECKPOINT" --prompt "$long" "${SETTINGS[@]}"
  passed a_prompt_longer_than_the_kept_blocks_answers
}

# Which keys the program states for the activation is its own reading of the config
# (the hole).
another_activation_is_refused() {
  silu=$(copy silu '.text_config.hidden_act = "silu"')
  run refused generate --model "$silu" --prompt "$FIRST" "${SETTINGS[@]}"
  refused_with "Error: $SETTINGS_STEP: $UNIMPLEMENTED; observed: $silu/config.json declares hidden_act Some(\"silu\"); MiniMax-M3's feed-forwards are swigluoai; the config states " \
    "; fix: $UNIMPLEMENTED_FIX"
  passed another_activation_is_refused
}

another_block_score_is_refused() {
  summed=$(copy summed-blocks '.text_config.sparse_attention_config.sparse_score_type = "sum"')
  run refused generate --model "$summed" --prompt "$FIRST" "${SETTINGS[@]}"
  refused_with "Error: $SETTINGS_STEP: $UNIMPLEMENTED; observed: $summed/config.json declares sparse_score_type Some(\"sum\"); $OWN_NAME scores a key block by its best key (max); the config states sparse_attention_config.sparse_score_type: \"sum\"; fix: $UNIMPLEMENTED_FIX"
  passed another_block_score_is_refused
}

index_heads_not_one_per_key_value_head_are_refused() {
  shared=$(copy shared-index-heads '.text_config.sparse_attention_config.sparse_num_index_heads = .text_config.num_key_value_heads + .text_config.num_key_value_heads')
  run refused generate --model "$shared" --prompt "$FIRST" "${SETTINGS[@]}"
  groups=$(jq '.text_config.num_key_value_heads' "$CHECKPOINT/config.json")
  refused_with "Error: $SETTINGS_STEP: $CONTRADICTORY; observed: $shared/config.json declares $((groups * 2)) index heads (sparse_num_index_heads) and a different num_key_value_heads; MiniMax-M3 chooses one block selection per key-value head; the config states sparse_attention_config.sparse_num_index_heads: $((groups * 2)), num_key_value_heads: $groups; fix: $CONTRADICTORY_FIX"
  passed index_heads_not_one_per_key_value_head_are_refused
}

greedy_decoding_answers
the_batch_answer_is_the_single_prompt_answer
a_prompt_longer_than_the_kept_blocks_answers
another_activation_is_refused
another_block_score_is_refused
index_heads_not_one_per_key_value_head_are_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
