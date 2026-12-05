#!/bin/sh
# Real test of `tune sft` on a text-only checkpoint asked for its image path,
# through the built binary on the four-layer text fixture
# tests/runtime/harness.sh writes (`<program>.model.vision`):
#   * examples that show images are refused: the checkpoint states no
#     vision_config, so it has no tower to read them with (absent);
#   * --train-vision tower is refused: there is no tower for an adapter to
#     sit beside (untrainable);
#   * --full with --train-vision tower is refused: a full-parameter run
#     places no adapter (full-unadapted).
# No refused run writes an adapter.
#
# Usage: tests/models/vision/sft.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=vision-sft . "$(dirname "$0")/../../runtime/harness.sh"

cp docs/examples/tuning/examples.json "$ROOT/examples.json"
TRAIN="--rank 2 --alpha 4 --targets query,value --layers all --epochs 1 --learning-rate 0.001 --accumulation 1 --warmup-steps 0 --max-sequence 64 --batch-size 1 --seed 1"

examples_that_show_images_to_a_text_checkpoint_are_refused() {
  : >"$ROOT/example-image.png"
  jq '.examples[0].images = ["example-image.png"]' "$ROOT/examples.json" >"$ROOT/shown.json"
  # shellcheck disable=SC2086
  run 1 tune sft --model "$MODEL" --examples "$ROOT/shown.json" --output "$ROOT/shown/adapter.safetensors" $TRAIN
  said "config states no vision_config, or it is not a Llama-layout decoder, so it has no vision tower to read an image with"
  [ ! -e "$ROOT/shown/adapter.safetensors" ] || fail "a refused run wrote an adapter"
  passed examples_that_show_images_to_a_text_checkpoint_are_refused
}

vision_adapters_on_a_text_checkpoint_are_refused() {
  # shellcheck disable=SC2086
  run 1 tune sft --model "$MODEL" --examples "$ROOT/examples.json" --output "$ROOT/tower/adapter.safetensors" $TRAIN --train-vision tower
  said "config states no vision_config, so it has no tower for an adapter to sit beside"
  [ ! -e "$ROOT/tower/adapter.safetensors" ] || fail "a refused run wrote an adapter"
  passed vision_adapters_on_a_text_checkpoint_are_refused
}

vision_adapters_on_a_full_run_are_refused() {
  run 1 tune sft --model "$MODEL" --examples "$ROOT/examples.json" --output "$ROOT/full" --full \
    --epochs 1 --learning-rate 0.0001 --accumulation 1 --warmup-steps 0 --max-sequence 64 --batch-size 1 --seed 1 --train-vision tower
  said "a full-parameter run trains the decoder's own weights and places no adapter, so --train-vision tower would train nothing"
  [ ! -e "$ROOT/full/model.safetensors" ] || fail "a refused run wrote weights"
  passed vision_adapters_on_a_full_run_are_refused
}

examples_that_show_images_to_a_text_checkpoint_are_refused
vision_adapters_on_a_text_checkpoint_are_refused
vision_adapters_on_a_full_run_are_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
