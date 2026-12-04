#!/bin/sh
# Real test of `vector train` given a pair that shows images, through the
# built binary on the four-layer text fixture tests/runtime/harness.sh writes:
# training a steering vector reads its pairs as text only, so the pair naming
# an image is refused (`<program>.model.vision.pair-images-unread`) and no
# artifact is written. The image is never read: the refusal comes first.
#
# Usage: tests/models/vision/train.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=vision-train . "$(dirname "$0")/../../runtime/harness.sh"

a_pair_that_shows_images_is_refused() {
  : >"$ROOT/example-image.png"
  jq '.pairs[0].images = ["example-image.png"]' docs/examples/pairs.json >"$ROOT/shown.json"
  run 1 vector train --model "$MODEL" --pairs "$ROOT/shown.json" --output "$ROOT/calm.json" --layers 1
  said "reading pair 0 of calm to read steering activations from: pair 0 names 1 image(s), and read steering activations from reads text only: its passes hand the model no image features, so the image tokens would be read as text"
  [ ! -e "$ROOT/calm.json" ] || fail "a refused training wrote an artifact"
  passed a_pair_that_shows_images_is_refused
}

a_pair_that_shows_images_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
