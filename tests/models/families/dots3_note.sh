#!/usr/bin/env bash
# Real test of the `dots3_note` family (Dots3-Note) through the built binary,
# on a local copy of the released BF16 checkpoint `dots-studio/dots3-note-prev`
# named by DOTS3_NOTE_CHECKPOINT. The Hub holds no smaller Dots3-Note
# checkpoint, so the test runs where that one fits.
#
# Its layers alternate the two kinds the product builds apart: `full_attention`
# layers run latent attention with the sparse-attention indexer, and
# `sliding_attention` layers their own narrower latent attention (64 heads,
# their own ranks and head parts, rotated by `swa_rope_theta`) through
# `sliding_window_size`; both norm the shared rotated key part, rescale their
# bottlenecks and gate every head by `g_proj`.
#
# It checks that greedy decoding answers, that the batch path answers the
# same, and that a config the product does not implement is refused with its whole
# sentence (src/failures/model/config.rs, src/runtime/load/family/latent/dots3.rs):
# an attention gate other than `headwise`, and sliding-window heads rotating
# another width than the full-attention ones. Every command, whether it was
# accepted, and its answer go to the run's report.txt; a failed check stops
# the run (set -e) after naming itself there.
#
# Usage: BINARY=.build/kompilator/release/<program> DOTS3_NOTE_CHECKPOINT=/path/to/dots3-note-prev the product's `TEST_MAX_NEW_TOKENS` variable=<n> the product's `TEST_SEED` variable=<n> tests/models/families/dots3_note.sh
set -eu
cd "$(dirname "$0")/../../.."
. tests/support/names.sh
BIN=${BINARY:?set BINARY to the ${OWN_ID} binary under test, e.g. BINARY=.build/kompilator/release/${OWN_ID}}
CHECKPOINT=${DOTS3_NOTE_CHECKPOINT:?set DOTS3_NOTE_CHECKPOINT to a local copy of dots-studio/dots3-note-prev}
RUN="$(date -u +%Y%m%dT%H%M%SZ)-$$"
ROOT="$PWD/target/real-tests/models/dots3_note-$RUN"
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
# The settings refusal of a variant the decoder does not implement
# (SETTINGS_UNIMPLEMENTED, src/failures/model/config.rs), around what its site says.
UNIMPLEMENTED="reading the decoder's settings from the checkpoint's config: the config states a variant of a setting (an activation, a norm, a router score, a rotation, a layer kind) that $OWN_NAME's decoder for its family does not implement, so the decoder would compute another model than the weights were trained as"
UNIMPLEMENTED_FIX="load a checkpoint of a variant $OWN_NAME implements for the family (docs/guide/models/families/decoders.md lists the families $OWN_NAME runs); \`$OWN_PROGRAM support report --description \"…\"\` asks $OWN_NAME's maintainers for this one"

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

a_gate_other_than_headwise_is_refused() {
  elementwise=$(copy elementwise-gate '.swa_attention_gate_type = "elementwise"')
  run refused generate --model "$elementwise" --prompt "$FIRST" "${SETTINGS[@]}"
  check "a refused run prints no answer" "$out" ""
  check "the refusal" "$err" "Error: $UNIMPLEMENTED; observed: $elementwise/config.json declares swa_attention_gate_type Some(\"elementwise\"); $OWN_NAME implements Dots3-Note's headwise gate; the config states swa_attention_gate_type: \"elementwise\"; fix: $UNIMPLEMENTED_FIX"
  passed a_gate_other_than_headwise_is_refused
}

a_sliding_window_rotation_of_another_width_is_refused() {
  wider=$(copy wider-window-rotation '.swa_qk_rope_head_dim = .qk_rope_head_dim + .qk_rope_head_dim')
  run refused generate --model "$wider" --prompt "$FIRST" "${SETTINGS[@]}"
  rotated=$(jq '.qk_rope_head_dim' "$CHECKPOINT/config.json")
  check "a refused run prints no answer" "$out" ""
  check "the refusal" "$err" "Error: $UNIMPLEMENTED; observed: $wider/config.json rotates $((rotated * 2)) components per sliding-window head and $rotated per full-attention head; $OWN_NAME builds both rotations at one width; the config states swa_qk_rope_head_dim: $((rotated * 2)), qk_rope_head_dim: $rotated; fix: $UNIMPLEMENTED_FIX"
  passed a_sliding_window_rotation_of_another_width_is_refused
}

greedy_decoding_answers
the_batch_answer_is_the_single_prompt_answer
a_gate_other_than_headwise_is_refused
a_sliding_window_rotation_of_another_width_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
