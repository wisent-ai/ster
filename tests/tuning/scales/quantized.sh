#!/bin/sh
# Real test of a frozen base held quantized (`--precision q8` and `q4`),
# through the program's `tune sft`, the program's `tune evaluate` and the program's `generate` on the
# four-layer fixture:
#
# - every decoder projection weight is held quantized or, for a row that
#   is not whole blocks, kept at f32, and the run says how many of each;
# - the quantized base scores the examples within a hair of the f32 base
#   (Q8_0 closer than Q4_0), so the projections multiply by the weights'
#   dequantization;
# - adapters train against the quantized base and lower its loss.
#
# Usage: tests/tuning/scales/quantized.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=quantized
. "$(dirname "$0")/../harness.sh"

# loss ARGS...: the loss the program's `tune evaluate` reports on the examples.
loss() {
  run 0 tune evaluate --model "$MODEL" --examples "$ROOT/examples.json" --max-sequence 64 --batch-size 1 "$@"
  printf '%s' "$out" | jq -r '.loss'
}
# held PRECISION: the "N projection weights held at PRECISION, M kept" line
# the last run said, as "N M".
held() {
  sed -n "s/.*: \\([0-9]*\\) projection weights held at $1, \\([0-9]*\\) kept at f32.*/\\1 \\2/p" "$ROOT/stderr" | tail -n 1
}

every_projection_is_held_or_kept() {
  bare=$(loss)
  for precision in q8 q4; do
    quantized=$(loss --precision "$precision")
    counts=$(held "$precision")
    [ -n "$counts" ] || fail "the $precision run did not say what it held: $(cat "$ROOT/stderr")"
    # shellcheck disable=SC2086
    set -- $counts
    # Four layers of query, key, value, output, gate, up and down.
    [ "$(($1 + $2))" -eq 28 ] && [ "$1" -gt 0 ] || fail "the $precision run held $1 and kept $2 of the fixture's 28 projections"
    eval "loss_$precision=$quantized"
  done
  # shellcheck disable=SC2154
  jq -en --argjson bare "$bare" --argjson q8 "$loss_q8" --argjson q4 "$loss_q4" \
    '(($q8 - $bare) | fabs) < 0.01 and (($q4 - $bare) | fabs) < 0.05 and (($q8 - $bare) | fabs) <= (($q4 - $bare) | fabs)' >/dev/null \
    || fail "the quantized bases scored too far from the f32 base: f32 $bare, q8 $loss_q8, q4 $loss_q4"
  passed every_projection_is_held_or_kept
}

adapters_train_against_a_quantized_base() {
  tune 0 sft "$SFT" --precision q4 --learning-rate 0.05 --epochs 3 --output "$ROOT/q4/adapter.safetensors"
  base=$(loss --precision q4)
  adapted=$(loss --precision q4 --adapter "$ROOT/q4/adapter.safetensors")
  jq -en --argjson base "$base" --argjson adapted "$adapted" '$adapted < $base' >/dev/null \
    || fail "the adapters trained on the q4 base did not lower its loss: base $base, adapted $adapted"
  run 0 generate --model "$MODEL" --prompt "describe the sea ." --max-new-tokens 4 --temperature 0 --seed 1 --precision q4 \
    --adapter "$ROOT/q4/adapter.safetensors"
  passed adapters_train_against_a_quantized_base
}

every_projection_is_held_or_kept
adapters_train_against_a_quantized_base

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
