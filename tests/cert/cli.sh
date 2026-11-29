#!/bin/sh
# Real test of `ster cert emit` and `ster cert verify` through the built binary
# (docs/guide/cert.md), on the four-layer fixture tests/runtime/harness.sh
# writes. The concept `calm` is a steering artifact `ster vector train` trains
# at layer 1 from docs/examples/pairs.json; the prompt's states are the ones
# `ster extract` reads from the same fixture. Its projection p = <h, v> is
# worked out here from those two files, so a policy holding calm at p + 1
# passes and one holding it at p - 1 is refused. The test reads back what
# emit wrote and printed:
# - the verdict, and the concept's raw projection (p) and threshold;
# - the SHA-256 of the prompt, the response and the fixture's weights,
#   recomputed here;
# - that no text of the prompt or the response is in the receipt;
# - that verify finds the written receipt valid, unsigned and hashing to
#   what it claims, and names a receipt whose verdict was changed after
#   hashing.
#
# Usage: tests/cert/cli.sh   (STER selects the binary, default .build/kompilator/debug/ster)
AREA=cert-cli . "$(dirname "$0")/../runtime/harness.sh"

PROMPT_TEXT="the sea is calm and quiet tonight ."
RESPONSE_TEXT="the harbor lies still for Ada ."
printf '%s' "$PROMPT_TEXT" >"$ROOT/prompt.txt"
printf '%s' "$RESPONSE_TEXT" >"$ROOT/response.txt"
run 0 vector train --model "$MODEL" --pairs docs/examples/pairs.json --output "$ROOT/calm.json" --layers 1
run 0 extract --model "$MODEL" --input docs/examples/prompts.json --output "$ROOT/states.json" --layers 1

# p = <h, v>: the prompt's state at layer 1 against calm's layer-1 direction.
P=$(jq -n --slurpfile s "$ROOT/states.json" --slurpfile v "$ROOT/calm.json" --arg prompt "$PROMPT_TEXT" '
  ($s[0].records[] | select(.prompt == $prompt) | .layers["1"]) as $h
  | ($v[0].vectors[] | select(.layer == 1) | .values) as $d
  | [range(0; $h | length) | $h[.] * $d[.]] | add')
[ -n "$P" ] && [ "$P" != null ] || fail "no state of the prompt at layer 1 in $ROOT/states.json"

sha() { shasum -a 256 "$1" | cut -d' ' -f1; }
# A directory's weights: the SHA-256 of "<file> <sha256>\n" of each *.safetensors, by name.
WEIGHTS=$(cd "$MODEL" && for file in $(ls -- *.safetensors | LC_ALL=C sort); do
  printf '%s %s\n' "$file" "$(sha "$file")"; done | shasum -a 256 | cut -d' ' -f1)

# policy NAME THRESHOLD: a policy holding calm at THRESHOLD, beside the artifact.
policy() {
  jq -n --argjson t "$2" '{concepts: [{concept_id: "calm", layer: 1, vector_path: "calm.json", threshold: $t}]}' >"$ROOT/$1"
}
# emit EXPECTED POLICY RECEIPT
emit() {
  run "$1" cert emit --model "$MODEL" --weights "$MODEL" --prompt "$ROOT/prompt.txt" --response "$ROOT/response.txt" \
    --policy "$ROOT/$2" --activations "$ROOT/states.json" --output "$ROOT/$3"
}
# near A B: A and B agree to 1e-4 of the larger's size.
near() {
  jq -en --argjson a "$1" --argjson b "$2" '(($a - $b) | fabs) <= 1e-4 * ([1, ($a | fabs), ($b | fabs)] | max)' >/dev/null \
    || fail "$3: $1 is not $2"
}

a_concept_within_its_threshold_passes_and_the_receipt_names_what_was_measured() {
  policy within.json "$(jq -n --argjson p "$P" '$p + 1')"
  emit 0 within.json within-receipt.json
  printed=$out
  [ "$(echo "$printed" | jq -r .verdict)" = pass ] || fail "the verdict is not pass: $printed"
  [ "$(echo "$printed" | jq -r .schema)" = wisent.inference-receipt.v1 ] || fail "another schema: $printed"
  [ "$(echo "$printed" | jq -r '.concepts | length')" = 1 ] || fail "not one concept: $printed"
  [ "$(echo "$printed" | jq -r '.concepts[0].concept_id')" = calm ] || fail "the concept is not calm: $printed"
  [ "$(echo "$printed" | jq -r '.concepts[0].within_bound')" = true ] || fail "calm is not within bound: $printed"
  [ "$(echo "$printed" | jq -r '.concepts[0].steered')" = false ] || fail "emit claims a clamp: $printed"
  near "$(echo "$printed" | jq '.concepts[0].raw_projection')" "$P" "the raw projection is <h, v>"
  near "$(echo "$printed" | jq '.concepts[0].clamped_projection')" "$P" "emit clamps nothing"
  [ "$(echo "$printed" | jq -r .io_digests.prompt_sha256)" = "$(sha "$ROOT/prompt.txt")" ] || fail "the prompt's digest differs: $printed"
  [ "$(echo "$printed" | jq -r .io_digests.response_sha256)" = "$(sha "$ROOT/response.txt")" ] || fail "the response's digest differs: $printed"
  [ "$(echo "$printed" | jq -r .model.weights_sha256)" = "$WEIGHTS" ] || fail "the weights' digest differs: $printed"
  [ "$(echo "$printed" | jq -r .model.id)" = "$MODEL" ] || fail "the model is not the one named: $printed"
  [ "$(echo "$printed" | jq -r .kernel_proof.proof_class)" = assumed ] || fail "a proof class was claimed: $printed"
  [ "$(echo "$printed" | jq -r .signature.signature_b64)" = "" ] || fail "emit signed: $printed"
  written=$(cat "$ROOT/within-receipt.json")
  [ "$(echo "$written" | jq -S .)" = "$(echo "$printed" | jq -S .)" ] || fail "the written receipt is not the printed one"
  case "$written" in *"$PROMPT_TEXT"* | *"$RESPONSE_TEXT"*) fail "the receipt holds the prompt's or the response's text" ;; esac
  passed a_concept_within_its_threshold_passes_and_the_receipt_names_what_was_measured
}

the_written_receipt_verifies() {
  run 0 cert verify "$ROOT/within-receipt.json"
  [ "$(echo "$out" | jq -r .valid)" = true ] || fail "the receipt is not valid: $out"
  [ "$(echo "$out" | jq -r .verdict)" = pass ] || fail "verify reads another verdict: $out"
  [ "$(echo "$out" | jq -r .signature)" = unsigned ] || fail "verify reads a signature: $out"
  [ "$(echo "$out" | jq -c .faults)" = '[]' ] || fail "verify names faults: $out"
  claimed=$(jq -r .receipt_sha256 "$ROOT/within-receipt.json")
  [ "$(echo "$out" | jq -r .claimed_sha256)" = "$claimed" ] || fail "verify reads another claim: $out"
  [ "$(echo "$out" | jq -r .recomputed_sha256)" = "$claimed" ] || fail "the receipt hashes to another digest: $out"
  [ "$(echo "$out" | jq -r .receipt_id)" = "$(jq -r .receipt_id "$ROOT/within-receipt.json")" ] || fail "verify names another receipt: $out"
  passed the_written_receipt_verifies
}

a_receipt_changed_after_it_was_hashed_is_named() {
  jq '.verdict = "steered_pass"' "$ROOT/within-receipt.json" >"$ROOT/changed.json"
  run 1 cert verify "$ROOT/changed.json"
  [ "$(echo "$out" | jq -r .valid)" = false ] || fail "a changed receipt is valid: $out"
  echo "$out" | jq -e '.faults | any(test("it was changed after it was hashed"))' >/dev/null \
    || fail "verify does not name the change: $out"
  passed a_receipt_changed_after_it_was_hashed_is_named
}

a_concept_above_its_threshold_is_refused_and_still_written() {
  policy above.json "$(jq -n --argjson p "$P" '$p - 1')"
  emit 1 above.json above-receipt.json
  [ -f "$ROOT/above-receipt.json" ] || fail "a refused verdict wrote no receipt"
  [ "$(jq -r .verdict "$ROOT/above-receipt.json")" = refused ] || fail "the verdict is not refused"
  [ "$(jq -r '.concepts[0].within_bound' "$ROOT/above-receipt.json")" = false ] || fail "calm is within bound"
  run 0 cert verify "$ROOT/above-receipt.json"
  [ "$(echo "$out" | jq -r .verdict)" = refused ] || fail "verify reads another verdict: $out"
  passed a_concept_above_its_threshold_is_refused_and_still_written
}

a_concept_within_its_threshold_passes_and_the_receipt_names_what_was_measured
the_written_receipt_verifies
a_receipt_changed_after_it_was_hashed_is_named
a_concept_above_its_threshold_is_refused_and_still_written
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
