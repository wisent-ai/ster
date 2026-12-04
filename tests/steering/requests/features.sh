#!/bin/sh
# Real test of the program's `request vector/iti`, `vector/sae-feature` and
# `vector/sae-rank` (docs/guide/desktop-requests.md) through the built
# binary on the four-layer fixture: each writes byte for byte the artifact,
# or answers the document, its CLI command writes from the same inputs, and
# a body without a field the operation needs is refused (status 2). The
# autoencoder is tests/steering/autoencoder.sh's.
#
# Usage: tests/steering/requests/features.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=request-features . "$(dirname "$0")/../../runtime/harness.sh"
. tests/steering/autoencoder.sh
PAIRS="$PWD/docs/examples/pairs.json"
SAE="$ROOT/sae"
autoencoder "$SAE" 64 64

an_intervention_request_writes_what_the_command_writes() {
  request vector/iti "{\"model\":\"$MODEL\",\"pairs\":\"$PAIRS\",\"output\":\"$ROOT/iti-request.json\",\"layers\":\"1,2\",\"heads\":3,\"holdout\":0.5,\"chatTemplate\":\"off\"}"
  [ "$status" -eq 0 ] || fail "vector/iti did not complete: $out"
  run 0 vector iti --model "$MODEL" --pairs "$PAIRS" --output "$ROOT/iti-cli.json" --layers 1,2 --heads 3 --holdout 0.5 --chat-template off
  cmp -s "$ROOT/iti-request.json" "$ROOT/iti-cli.json" || fail "the request wrote another intervention than ${OWN_ID} vector iti"
  [ "$(echo "$result" | jq -cS .json.intervention)" = "$(echo "$out" | jq -cS .intervention)" ] \
    || fail "the request answered another head table than the command: $result"
  passed an_intervention_request_writes_what_the_command_writes
}

a_feature_request_writes_what_the_command_writes() {
  request vector/sae-feature "{\"model\":\"$MODEL\",\"sae\":\"$SAE\",\"layer\":1,\"feature\":3,\"output\":\"$ROOT/feature-request.json\"}"
  [ "$status" -eq 0 ] || fail "vector/sae-feature did not complete: $out"
  run 0 vector sae feature --model "$MODEL" --sae "$SAE" --layer 1 --feature 3 --output "$ROOT/feature-cli.json"
  cmp -s "$ROOT/feature-request.json" "$ROOT/feature-cli.json" || fail "the request wrote another feature than ${OWN_ID} vector sae feature"
  passed a_feature_request_writes_what_the_command_writes
}

a_ranking_request_answers_what_the_command_prints() {
  request vector/sae-rank "{\"model\":\"$MODEL\",\"sae\":\"$SAE\",\"pairs\":\"$PAIRS\",\"layer\":1,\"top\":4,\"chatTemplate\":\"off\"}"
  [ "$status" -eq 0 ] || fail "vector/sae-rank did not complete: $out"
  answered=$(echo "$result" | jq -cS .json)
  run 0 vector sae rank --model "$MODEL" --sae "$SAE" --pairs "$PAIRS" --layer 1 --top 4 --chat-template off
  [ "$answered" = "$(echo "$out" | jq -cS .)" ] || fail "the request ranked otherwise than the command: $answered"
  passed a_ranking_request_answers_what_the_command_prints
}

an_intervention_request_without_pairs_is_refused() {
  request vector/iti "{\"model\":\"$MODEL\",\"output\":\"$ROOT/none.json\",\"heads\":3,\"holdout\":0.5}"
  refused 2 field-blank "checking the vector/iti request: vector/iti requires the path of a pair set: the request's pairs field is absent or blank; observed: pairs: \"\"; fix: give the request's pairs field the path of a pair set, as the command line takes it in --pairs"
  [ ! -e "$ROOT/none.json" ] || fail "a refused request wrote $ROOT/none.json"
  passed an_intervention_request_without_pairs_is_refused
}

a_feature_request_without_an_autoencoder_is_refused() {
  request vector/sae-feature "{\"model\":\"$MODEL\",\"layer\":1,\"feature\":0,\"output\":\"$ROOT/none.json\"}"
  refused 2 field-blank "checking the vector/sae-feature request: vector/sae-feature requires a directory or Hugging Face repository holding a sparse autoencoder: the request's sae field is absent or blank; observed: sae: \"\"; fix: give the request's sae field a directory or Hugging Face repository holding a sparse autoencoder, as the command line takes it in --sae"
  passed a_feature_request_without_an_autoencoder_is_refused
}

a_ranking_request_without_pairs_is_refused() {
  request vector/sae-rank "{\"model\":\"$MODEL\",\"sae\":\"$SAE\",\"layer\":1,\"top\":4}"
  refused 2 field-blank "checking the vector/sae-rank request: vector/sae-rank requires the path of a pair set: the request's pairs field is absent or blank; observed: pairs: \"\"; fix: give the request's pairs field the path of a pair set, as the command line takes it in --pairs"
  passed a_ranking_request_without_pairs_is_refused
}

an_intervention_request_writes_what_the_command_writes
a_feature_request_writes_what_the_command_writes
a_ranking_request_answers_what_the_command_prints
an_intervention_request_without_pairs_is_refused
a_feature_request_without_an_autoencoder_is_refused
a_ranking_request_without_pairs_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
