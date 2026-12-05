#!/bin/sh
# Real test of the program's `request vector/inspect` (docs/guide/desktop-requests.md)
# through the built binary: an artifact the program's `vector train` wrote on the
# four-layer fixture is described by the request as the file holds it, the
# summary the program's `vector inspect` prints, and the file is left as it was. A
# body that names no artifact, or names it with a number, is refused
# (status 2). The run's home and fixture are tests/runtime/harness.sh's.
#
# Usage: tests/steering/requests/inspect.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=request-inspect . "$(dirname "$0")/../../runtime/harness.sh"
ARTIFACT="$ROOT/calm.json"
run 0 vector train --model "$MODEL" --pairs docs/examples/pairs.json --output "$ARTIFACT" --layers 1,3
cp "$ARTIFACT" "$ROOT/calm.copy.json"

an_artifact_is_described_as_it_is_written() {
  request vector/inspect "{\"artifact\":\"$ARTIFACT\"}"
  [ "$status" -eq 0 ] || fail "vector/inspect did not complete: $out"
  [ "$(echo "$result" | jq -r '.json.artifact | [.model, .trait_name, .method, .hidden_size] | join(" ")')" \
    = "$(jq -r '[.model, .trait_name, .method, .hidden_size] | join(" ")' "$ARTIFACT")" ] \
    || fail "the request describes another artifact than $ARTIFACT holds: $result"
  [ "$(echo "$result" | jq -c '[.json.artifact.layers[] | [.layer, .width]]')" \
    = "$(jq -c '[.vectors[] | [.layer, (.values | length)]]' "$ARTIFACT")" ] \
    || fail "the request describes other layers than $ARTIFACT holds: $result"
  answered=$(echo "$result" | jq -cS .json)
  run 0 vector inspect "$ARTIFACT"
  [ "$answered" = "$(echo "$out" | jq -cS .)" ] || fail "the request's summary is not the one ${OWN_ID} vector inspect prints: $answered"
  cmp -s "$ARTIFACT" "$ROOT/calm.copy.json" || fail "inspecting $ARTIFACT changed it"
  passed an_artifact_is_described_as_it_is_written
}

a_request_without_an_artifact_is_refused() {
  request vector/inspect '{}'
  refused 2 field-blank "checking the vector/inspect request: vector/inspect requires the path of a steering artifact: the request's artifact field is absent or blank; observed: artifact: \"\"; fix: give the request's artifact field the path of a steering artifact, as the command line takes it in the ARTIFACT argument of \`${OWN_ID} vector inspect\`"
  passed a_request_without_an_artifact_is_refused
}

# serde_json stops at the value it cannot take: after the 1, at column 13
# of the 14 bytes.
an_artifact_named_by_a_number_is_refused() {
  request vector/inspect '{"artifact":1}'
  refused 2 body-shape "reading the body of request vector/inspect: request body does not match the operation schema: a field vector/inspect requires is missing, a field it does not take is present, or a field holds another type or value than it takes; observed: 14 bytes; at line 1, column 13: invalid type: integer \`1\`, expected a string at line 1 column 13; fix: send the body docs/guide/desktop-requests.md gives for vector/inspect: one JSON object with the fields it names, in camelCase"
  passed an_artifact_named_by_a_number_is_refused
}

an_artifact_is_described_as_it_is_written
a_request_without_an_artifact_is_refused
an_artifact_named_by_a_number_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
