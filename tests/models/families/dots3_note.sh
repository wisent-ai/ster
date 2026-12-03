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
# same, and that a config the product does not implement is refused by name: an
# attention gate other than `headwise`, and sliding-window heads rotating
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
mkdir -p "$ROOT/home"
# The binary runs under this run's own home, never the operator's; the
# checkpoint is a local directory, so no Hub cache is read.
export HOME="$ROOT/home" HF_HOME="$ROOT/home/huggingface"
mkdir -p "$HOME"
export TMPDIR="$HOME"
echo "revision: $(git --no-optional-locks rev-parse HEAD)$(git --no-optional-locks diff --quiet || echo ' (dirty)')" >"$REPORT"
echo "binary: $BIN" >>"$REPORT"
echo "checkpoint: $CHECKPOINT" >>"$REPORT"

fail() {
  echo "FAIL: $1" | tee -a "$REPORT" >/dev/stderr
  false
}
# run accepted|refused ARGS...: the command must end the way named. An accepted
# run's answer is its stdout; a refused run's answer is everything it wrote.
run() {
  expected=$1
  shift
  if [ "$expected" = accepted ]; then
    if "$BIN" "$@" >"$ROOT/output" </dev/null; then outcome=accepted; else outcome=refused; fi
  else
    if "$BIN" "$@" &>"$ROOT/output" </dev/null; then outcome=accepted; else outcome=refused; fi
  fi
  out=$(cat "$ROOT/output")
  printf '$ '"${OWN_ID}"' %s\noutcome: %s\noutput: %s\n\n' "$*" "$outcome" "$out" >>"$REPORT"
  [ "$outcome" = "$expected" ] || fail "$* was $outcome, expected $expected: $out"
}
check() {
  [ "$2" = "$3" ] || fail "$1: got '$2', expected '$3'"
  echo "ok: $1 = $2" >>"$REPORT"
}
refused() {
  case "$out" in
    *"$1"*) echo "ok: refused with: $1" >>"$REPORT" ;;
    *) fail "expected a refusal containing '$1', got: $out" ;;
  esac
}

[ -f "$CHECKPOINT/config.json" ] || fail "$CHECKPOINT holds no config.json"
PROMPTS=docs/examples/prompts.json
FIRST=$(jq -r '.prompts | first' "$PROMPTS")
# The token budget and seed are the experiment's, stated by the caller.
TOKENS=$(required_own TEST_MAX_NEW_TOKENS "the experiment token budget") || exit 1
SEED=$(required_own TEST_SEED "the experiment seed") || exit 1
# Greedy decoding, so two paths can be compared: zero temperature is the
# native argmax boundary, https://<program>.wisent.com/docs/cli/generate
SETTINGS=(--max-new-tokens "$TOKENS" --temperature 0 --seed "$SEED" --chat-template off)

run accepted generate --model "$CHECKPOINT" --prompt "$FIRST" "${SETTINGS[@]}"
SINGLE=$out
ANSWERS="$ROOT/answers.json"
run accepted generate --model "$CHECKPOINT" --prompts "$PROMPTS" --output "$ANSWERS" "${SETTINGS[@]}"
check "the batch answer is the single-prompt answer" "$(jq -r 'first | .model_output' "$ANSWERS")" "$SINGLE"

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

ELEMENTWISE=$(copy elementwise-gate '.swa_attention_gate_type = "elementwise"')
run refused generate --model "$ELEMENTWISE" --prompt "$FIRST" "${SETTINGS[@]}"
refused "declares swa_attention_gate_type"

WIDER=$(copy wider-window-rotation '.swa_qk_rope_head_dim = .qk_rope_head_dim + .qk_rope_head_dim')
run refused generate --model "$WIDER" --prompt "$FIRST" "${SETTINGS[@]}"
refused "per sliding-window head"

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
