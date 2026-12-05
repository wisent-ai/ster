#!/bin/sh
# Real test of `<program> vector export --format gguf` and `<program> vector import
# --format gguf` (`<program>.vector.interop`), through the built binary on the
# four-layer fixture:
#
# - a direction the program's `vector train` fits at layers 1 and 2 is written as the
#   control vector tensors direction.2 and direction.3 (llama.cpp counts
#   layers from 1) with the fixture's model_type as its hint, and read back
#   as the same unit directions at the same layers, steering the program's `generate`
#   exactly as the artifact it came from;
# - a file that is no control vector, a control vector of another width and
#   one past the model's layers are refused.
#
# Usage: tests/steering/interop.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=steering-interop . "$(dirname "$0")/../runtime/harness.sh"
PAIRS=docs/examples/pairs.json

run 0 vector train --model "$MODEL" --pairs "$PAIRS" --output "$ROOT/calm.json" --layers 1,2 --chat-template off

# handwritten NAME LAYER WIDTH: a steering artifact for the fixture whose one
# vector, at LAYER, holds WIDTH values of 0.5.
handwritten() {
  jq -n --arg model "$MODEL" --argjson layer "$2" --argjson width "$3" '{schema_version: 1,
    product: "'"${OWN_ID}"'", model: $model, model_revision: null, trait_name: "calm", method: "handmade",
    hidden_size: $width, vectors: [{layer: $layer, values: [range($width) | 0.5], train_margin: 0,
    train_accuracy: 0}]}' >"$ROOT/$1.json"
}

a_trained_direction_survives_the_round_trip() {
  run 0 vector export --model "$MODEL" --vector "$ROOT/calm.json" --format gguf --output "$ROOT/calm.gguf"
  hint=$(jq -r .model_type "$MODEL/config.json")
  printf '%s' "$out" | jq -e --arg hint "$hint" '.tensors == ["direction.2", "direction.3"] and .model_hint == $hint' >/dev/null \
    || fail "the control vector does not name layers 1 and 2 as direction.2 and direction.3 with the fixture's hint: $out"
  run 0 vector import --model "$MODEL" --input "$ROOT/calm.gguf" --format gguf --trait-name calm --output "$ROOT/imported.json"
  jq -n -e --slurpfile original "$ROOT/calm.json" --slurpfile imported "$ROOT/imported.json" '
    ($original[0].vectors | map(.layer)) == ($imported[0].vectors | map(.layer))
    and ([range($original[0].vectors | length) as $i
      | [$original[0].vectors[$i].values, $imported[0].vectors[$i].values] | transpose[] | (.[0] - .[1]) | fabs]
      | max) < 0.000001
    and $imported[0].method == "control-vector"' >/dev/null \
    || fail "the imported artifact holds other directions than the exported one: $(cat "$ROOT/imported.json")"
  generate 0 "$MODEL" "describe the sea ." --vector "$ROOT/calm.json" --strength 8
  original=$out
  generate 0 "$MODEL" "describe the sea ." --vector "$ROOT/imported.json" --strength 8
  [ "$out" = "$original" ] || fail "the imported direction steered to '$out' where the original steers to '$original'"
  passed a_trained_direction_survives_the_round_trip
}

a_file_that_is_no_control_vector_is_refused() {
  printf 'not a gguf file' >"$ROOT/text.gguf"
  run 1 vector import --model "$MODEL" --input "$ROOT/text.gguf" --format gguf --trait-name calm --output "$ROOT/none.json"
  # The holes are the GGUF reader's words for what it could not read, said twice.
  said "Error: reading the control vector $ROOT/text.gguf: $ROOT/text.gguf is not a llama.cpp control vector: " \
    "; observed: $ROOT/text.gguf: " \
    "; fix: name a GGUF file whose general.architecture is controlvector, as repeng's export_gguf and llama.cpp's cvector-generator write"
  [ ! -e "$ROOT/none.json" ] || fail "a refused import wrote $ROOT/none.json"
  passed a_file_that_is_no_control_vector_is_refused
}

a_control_vector_of_another_width_is_refused() {
  handwritten narrow 1 32
  run 0 vector export --model "$MODEL" --vector "$ROOT/narrow.json" --format gguf --output "$ROOT/narrow.gguf"
  run 1 vector import --model "$MODEL" --input "$ROOT/narrow.gguf" --format gguf --trait-name calm --output "$ROOT/none.json"
  said "Error: reading the control vector $ROOT/narrow.gguf for $MODEL: its direction.2 holds 32 values, and $MODEL's residual stream is 64 wide; observed: direction.2: 32 values; hidden_size 64; fix: import the control vector against the model it was made for"
  passed a_control_vector_of_another_width_is_refused
}

a_control_vector_past_the_model_is_refused() {
  handwritten deep 9 64
  run 0 vector export --model "$MODEL" --vector "$ROOT/deep.json" --format gguf --output "$ROOT/deep.gguf"
  run 1 vector import --model "$MODEL" --input "$ROOT/deep.gguf" --format gguf --trait-name calm --output "$ROOT/none.json"
  said "Error: reading the control vector $ROOT/deep.gguf for $MODEL: its direction.10 is added after layer 10 as llama.cpp counts them from 1, and $MODEL's layers are 1 to 4 that way; observed: direction.10; 4 layers; fix: import the control vector against the model it was made for"
  passed a_control_vector_past_the_model_is_refused
}

a_trained_direction_survives_the_round_trip
a_file_that_is_no_control_vector_is_refused
a_control_vector_of_another_width_is_refused
a_control_vector_past_the_model_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
