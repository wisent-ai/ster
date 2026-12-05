#!/bin/sh
# Real test of `extract` given a prompt that shows images, through the built
# binary on the four-layer text fixture tests/runtime/harness.sh writes:
# extract reads its prompts as text only, so the prompt naming an image is
# refused (`<program>.model.vision.prompt-images-unread`) and no activations
# are written. The image is never read: the refusal comes first.
#
# Usage: tests/models/vision/extract.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=vision-extract . "$(dirname "$0")/../../runtime/harness.sh"

a_prompt_that_shows_images_is_refused() {
  : >"$ROOT/example-image.png"
  jq -n '{prompts: [{prompt: "the sea is calm and quiet tonight .", images: ["example-image.png"]}, "thunder rolls loud over the harbor tonight ."]}' >"$ROOT/shown.json"
  run 1 extract --model "$MODEL" --input "$ROOT/shown.json" --output "$ROOT/states.json" --layers 1
  said "reading prompt 0 of the prompt set to extract activations of: prompt 0 names 1 image(s), and extract activations of reads its prompts as text only: no image features reach the model, so the image tokens would be read as text"
  [ ! -e "$ROOT/states.json" ] || fail "a refused extract wrote activations"
  passed a_prompt_that_shows_images_is_refused
}

a_prompt_that_shows_images_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
