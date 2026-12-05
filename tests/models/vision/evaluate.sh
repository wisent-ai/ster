#!/bin/sh
# Real test of `tune evaluate` given an example that shows images, through the
# built binary on the four-layer text fixture tests/runtime/harness.sh writes:
# evaluation scores text only, so the example naming an image is refused
# (`<program>.model.vision.images-unread`). The image is never read: the
# refusal comes first.
#
# Usage: tests/models/vision/evaluate.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=vision-evaluate . "$(dirname "$0")/../../runtime/harness.sh"

an_example_that_shows_images_is_refused() {
  : >"$ROOT/example-image.png"
  jq '.examples[0].images = ["example-image.png"]' docs/examples/tuning/examples.json >"$ROOT/shown.json"
  run 1 tune evaluate --model "$MODEL" --examples "$ROOT/shown.json" --max-sequence 64 --batch-size 1
  said "example 0 names 1 image(s), and evaluate scores text only: its passes hand the model no image features, so the image tokens would be read as text"
  passed an_example_that_shows_images_is_refused
}

an_example_that_shows_images_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
