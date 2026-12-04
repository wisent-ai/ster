#!/bin/sh
# Real test of sequence packing (the program's `tune sft --pack`), through the
# built binary on the four-layer fixture, whose rotary attention reads
# relative positions only:
#
# - a run packing every forward's examples into one row trains as a run
#   reading them one a padded row does — its first, final and last epoch's
#   losses equal to the fourth decimal — so each packed example reads only
#   itself;
# - a row narrower than --max-sequence, and a model under tiled attention,
#   are refused.
#
# Usage: tests/tuning/scales/packing.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=packing
. "$(dirname "$0")/../harness.sh"

ABSENT="$ROOT/no-such-model"

a_packed_run_trains_as_a_padded_one() {
  tune 0 sft "$SFT" --batch-size 4 --epochs 2 --output "$ROOT/padded/adapter.safetensors"
  padded=$(printf '%s' "$out" | jq -c '[.first_loss, .final_loss, .mean_final_epoch_loss] | map(. * 10000 | round)')
  tune 0 sft "$SFT" --batch-size 4 --epochs 2 --pack 256 --output "$ROOT/packed/adapter.safetensors"
  packed=$(printf '%s' "$out" | jq -c '[.first_loss, .final_loss, .mean_final_epoch_loss] | map(. * 10000 | round)')
  [ "$packed" = "$padded" ] || fail "packing changed the step losses: padded $padded, packed $packed"
  passed a_packed_run_trains_as_a_padded_one
}

a_pack_narrower_than_an_example_is_refused() {
  tune 2 sft "$SFT" --model "$ABSENT" --pack 16
  said "Error: packing the examples into rows of 16 tokens: an example may be as long as --max-sequence 64 tokens, and a row of 16 could not hold it; observed: --pack 16; --max-sequence 64; fix: give --pack at least 64, or leave it out to read one example a row"
  passed a_pack_narrower_than_an_example_is_refused
}

a_model_that_cannot_pack_is_refused() {
  tune 1 sft "$SFT" --pack 256 --attention-query-tile 8 --attention-key-tile 8 --output "$ROOT/tiled/adapter.safetensors"
  said "Error: packing the examples of a run on $MODEL: tiled attention builds no mask a packing could extend, so an example packed beside others would not read what it reads alone; observed: --pack 256 on $MODEL; fix: leave --pack out on this model, so each example reads one row of its own"
  [ ! -e "$ROOT/tiled/adapter.safetensors" ] || fail "a refused run wrote an adapter"
  passed a_model_that_cannot_pack_is_refused
}

a_packed_run_trains_as_a_padded_one
a_pack_narrower_than_an_example_is_refused
a_model_that_cannot_pack_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
