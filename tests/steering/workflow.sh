#!/bin/sh
# Real test of how reading a prompt set (`<program>.prompts`), exporting states
# (`<program>.extract`), comparing artifacts (`<program>.vector.compare`) and
# projecting a pair set (`<program>.vector.project`) fail, through the built
# binary on the four-layer fixture. Two artifacts are trained at layers 1
# and 2 and one at layer 3; each test names an input that is wrong in one
# way and reads what was refused and what was written. The run's home and
# fixture are tests/runtime/harness.sh's.
#
# Usage: tests/steering/workflow.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=steering-workflow . "$(dirname "$0")/../runtime/harness.sh"
train() {
  run 0 vector train --model "$ROOT/base" --pairs docs/examples/pairs.json --output "$1" --layers "$2"
}

CALM="$ROOT/calm.json"
LATE="$ROOT/late.json"
train "$CALM" 1,2
train "$LATE" 3
jq '.trait_name = "formal"' "$CALM" >"$ROOT/formal.json"
run 0 vector compare "$CALM" "$ROOT/formal.json" --clusters 1
passed "two artifacts sharing layers 1 and 2 are compared"

a_missing_prompt_set_is_refused() {
  run 1 extract --model "$ROOT/no-model" --input "$ROOT/absent.json" --output "$ROOT/x.json"
  # The hole is the system's words for the missing file.
  said "Error: reading the prompt set $ROOT/absent.json: no file is there: nothing at $ROOT/absent.json is the prompt set named; observed: path: $ROOT/absent.json (absent); its directory $ROOT; the system answered: " \
    "; fix: name a prompt set, a JSON object whose \"prompts\" lists one prompt per string as docs/examples/prompts.json does; \`ls -ln $ROOT\` shows what that directory holds"
  passed a_missing_prompt_set_is_refused
}

an_empty_prompt_set_is_refused() {
  echo '{"prompts": []}' >"$ROOT/empty.json"
  run 1 extract --model "$ROOT/no-model" --input "$ROOT/empty.json" --output "$ROOT/x.json"
  # The hole is the file's permission bits.
  said "Error: reading the prompt set $ROOT/empty.json: prompt set contains no prompts, so there is nothing to read the model with; observed: path: $ROOT/empty.json (a file, $(wc -c <"$ROOT/empty.json" | tr -d ' ') bytes, mode " \
    ", owner uid $(id -u)); prompts: []; fix: list at least one prompt under \"prompts\" in $ROOT/empty.json"
  [ ! -e "$ROOT/x.json" ] || fail "a refused extract wrote $ROOT/x.json"
  passed an_empty_prompt_set_is_refused
}

states_that_are_not_finite_are_refused() {
  # Weights of 1e30 are finite in F32 and past F16's largest value.
  jq '.initialization.embedding.scale = 1e30 | .initialization.projection.scale = 1e30' \
    docs/examples/model/fixture.json >"$ROOT/huge.json"
  isolated "$BIN" model fixture create --from "$ROOT/huge.json" --output "$ROOT/huge" >>"$REPORT" 2>&1 \
    || fail "the overflowing fixture could not be written"
  run 1 extract --model "$ROOT/huge" --input docs/examples/prompts.json --output "$ROOT/x.json" \
    --layers 1 --precision f16
  # The hole is where the f16 forward pass overflowed and what to, Candle's arithmetic.
  said "Error: reading prompt 0 of 2 at layer 1: the state the model reached holds a value that is not finite, and JSON has no spelling for one, so it would be written as null: the forward pass overflowed at this precision, or the weights hold one; observed: prompt 0 at layer 1: value " \
    "; precision f16; nothing was written to $ROOT/x.json; fix: read the prompts at a wider precision (--precision f32), or check the checkpoint's weights are finite"
  [ ! -e "$ROOT/x.json" ] || fail "an extract of states that are not finite wrote $ROOT/x.json"
  passed states_that_are_not_finite_are_refused
}

one_artifact_to_compare_is_refused() {
  run 2 vector compare "$CALM" --clusters 1
  said "Error: comparing the steering artifacts $CALM: vector compare needs at least two artifacts and got 1: a comparison is between directions; observed: artifacts named: 1 ($CALM); fix: name two or more steering artifacts fitted on one model, such as $OWN_PROGRAM vector compare calm.json formal.json --clusters 1"
  passed one_artifact_to_compare_is_refused
}

more_groups_than_artifacts_are_refused() {
  run 2 vector compare "$CALM" "$ROOT/formal.json" --clusters 3
  said "Error: comparing the steering artifacts $CALM, $ROOT/formal.json: --clusters 3 cannot group 2 artifacts: at most one group per artifact; observed: --clusters (a request's clusters) 3; artifacts: 2; fix: give --clusters from 1 to 2"
  passed more_groups_than_artifacts_are_refused
}

artifacts_of_two_models_are_refused() {
  jq '.trait_name = "other" | .model = "elsewhere"' "$CALM" >"$ROOT/other.json"
  run 1 vector compare "$CALM" "$ROOT/other.json" --clusters 1
  said "Error: comparing the steering artifacts calm, other: vector compare compares directions of one model: calm is $ROOT/base at width 64, other is elsewhere at width 64, and two models' residual streams share no basis; observed: calm: model $ROOT/base, hidden_size 64; other: model elsewhere, hidden_size 64; fix: compare artifacts fitted on one model; \`$OWN_PROGRAM vector inspect\` shows each artifact's model and hidden_size"
  passed artifacts_of_two_models_are_refused
}

a_layer_an_artifact_lacks_is_refused() {
  run 2 vector compare "$CALM" "$ROOT/formal.json" --clusters 1 --layers 1,3
  said "Error: comparing the steering artifacts calm, formal: layer 3 is not in calm's artifact, which carries layers 1, 2, and every compared layer must be carried by every artifact; observed: --layers 1,3; layers every artifact carries: 1, 2; fix: name only layers every artifact carries (1, 2), or leave --layers out to compare all of them"
  passed a_layer_an_artifact_lacks_is_refused
}

artifacts_sharing_no_layer_are_refused() {
  run 1 vector compare "$CALM" "$LATE" --clusters 1
  said "Error: comparing the steering artifacts calm, calm: the artifacts share no layer to compare at: no layer carries a direction in every one of them; observed: layers each artifact carries: calm [1, 2]; calm [3]; fix: train the artifacts at a common layer ($OWN_PROGRAM vector train --layers), or compare only the ones that share one"
  passed artifacts_sharing_no_layer_are_refused
}

a_direction_without_length_is_refused() {
  jq '.trait_name = "flat" | .vectors[0].values |= map(0)' "$CALM" >"$ROOT/flat.json"
  run 1 vector compare "$CALM" "$ROOT/flat.json" --clusters 1
  said "Error: comparing the steering artifacts calm, flat: flat's direction at layer 1 has length 0, so it has no angle to compare: every value is zero, or too small to measure; observed: flat: layer 1, 64 values, length 0; fix: train the flat vector again with $OWN_PROGRAM vector train, or leave layer 1 out with --layers"
  passed a_direction_without_length_is_refused
}

reads_that_do_not_vary_are_refused() {
  jq '.pairs = [.pairs[] | .positive = "the sea" | .negative = "the sea"]' docs/examples/pairs.json >"$ROOT/same.json"
  run 1 vector project --model "$ROOT/base" --pairs "$ROOT/same.json" --vector "$CALM" --layer 1 \
    --strength 1 --components 2
  said "Error: projecting the 8 pairs of the \"calm\" pair set at layer 1: the unsteered reads at layer 1 do not vary, so they have no component to project onto: every side reads the same state there; observed: 16 unsteered reads at layer 1, 2 component(s) asked for, none with variance; fix: give pairs whose sides differ, or read another --layer; layer 0 reads little more than the token embeddings"
  passed reads_that_do_not_vary_are_refused
}

a_missing_prompt_set_is_refused
an_empty_prompt_set_is_refused
states_that_are_not_finite_are_refused
one_artifact_to_compare_is_refused
more_groups_than_artifacts_are_refused
artifacts_of_two_models_are_refused
a_layer_an_artifact_lacks_is_refused
artifacts_sharing_no_layer_are_refused
a_direction_without_length_is_refused
reads_that_do_not_vary_are_refused
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
