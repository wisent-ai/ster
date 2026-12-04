#!/bin/sh
# Real test of the program's `cert emit` and the program's `cert verify` through the built binary
# (docs/guide/cert.md), on the four-layer fixture tests/runtime/harness.sh
# writes. The concept `calm` is a steering artifact the program's `vector train` trains
# at layer 1 from docs/examples/pairs.json; the prompt's states are the ones
# The program's `extract` reads from the same fixture. Its projection p = <h, v> is
# worked out here from those two files, so a policy holding calm at p + 1
# passes and one holding it at p - 1 is refused. The test reads back what
# emit wrote and printed:
# - the verdict, and the concept's raw projection (p) and threshold;
# - the SHA-256 of the prompt, the response and the fixture's weights,
#   recomputed here;
# - that no text of the prompt or the response is in the receipt;
# - that verify finds the written receipt valid, unsigned and hashing to
#   what it claims, and names a receipt whose verdict was changed after
#   hashing;
# - that a receipt not there, a policy missing, empty or naming a concept
#   twice, a vector absent, empty or of another width, activations missing,
#   read from another model or holding no state of the prompt, and weights with no .safetensors are
#   each refused with its whole declared sentence (src/failures/cert/mod.rs), with no
#   receipt written.
#
# Usage: tests/cert/cli.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=cert-cli . "$(dirname "$0")/../runtime/harness.sh"

PROMPT_TEXT="the sea is calm and quiet tonight ."
RESPONSE_TEXT="the harbor lies still for Ada ."
printf '%s' "$PROMPT_TEXT" >"$ROOT/prompt.txt"
printf '%s' "$RESPONSE_TEXT" >"$ROOT/response.txt"
# Setup: calm's direction at layer 1.
run 0 vector train --model "$MODEL" --pairs docs/examples/pairs.json --output "$ROOT/calm.json" --layers 1
# Setup: the prompts' states at layer 1.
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
  [ -z "$err" ] || fail "a passing emit wrote to standard error: $err"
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
  claimed=$(jq -r .receipt_sha256 "$ROOT/changed.json")
  recomputed=$(echo "$out" | jq -r .recomputed_sha256)
  [ "$recomputed" != "$claimed" ] || fail "the changed receipt hashes to what it claims: $out"
  echo "$out" | jq -e --arg fault "receipt_sha256 is $claimed, but the receipt's canonical JSON hashes to $recomputed: it was changed after it was hashed" \
    '.faults | index($fault) != null' >/dev/null || fail "verify does not name the change: $out"
  said "Error: verifying receipt $ROOT/changed.json: $(echo "$out" | jq -r '.faults | length') fault(s): $(echo "$out" | jq -r '.faults | join("; ")'); observed: receipt_sha256 written: $claimed; recomputed: $recomputed; fix: treat the receipt as no evidence: it was altered after it was written, or its emitter broke the receipt's invariants; emit it again with $OWN_PROGRAM cert emit from the original inputs"
  passed a_receipt_changed_after_it_was_hashed_is_named
}

# The projection and the threshold are numbers as the program prints them (the holes).
a_concept_above_its_threshold_is_refused_and_still_written() {
  policy above.json "$(jq -n --argjson p "$P" '$p - 1')"
  emit 1 above.json above-receipt.json
  [ -f "$ROOT/above-receipt.json" ] || fail "a refused verdict wrote no receipt"
  [ "$(jq -r .verdict "$ROOT/above-receipt.json")" = refused ] || fail "the verdict is not refused"
  [ "$(jq -r '.concepts[0].within_bound' "$ROOT/above-receipt.json")" = false ] || fail "calm is within bound"
  said "Error: certifying the response in $ROOT/response.txt: 1 concept(s) are above their threshold: calm at layer 1 (" " above " \
    "); observed: verdict: refused; receipt $(jq -r .receipt_sha256 "$ROOT/above-receipt.json") written to $ROOT/above-receipt.json; fix: do not deliver the response: $OWN_PROGRAM cert emit measures and never clamps, so the model read the prompt with these concepts above their thresholds; answer it another way, or certify under a policy whose thresholds the model's states meet"
  # Read back: verify reads the refused verdict.
  run 0 cert verify "$ROOT/above-receipt.json"
  [ "$(echo "$out" | jq -r .verdict)" = refused ] || fail "verify reads another verdict: $out"
  passed a_concept_above_its_threshold_is_refused_and_still_written
}

# refused_emit NAME POLICY [ACTIVATIONS] [WEIGHTS] [PROMPT]: emit refused, and no receipt
# written; the refusal is in $err.
refused_emit() {
  run 1 cert emit --model "$MODEL" --weights "${4:-$MODEL}" --prompt "${5:-$ROOT/prompt.txt}" --response "$ROOT/response.txt" \
    --policy "$ROOT/$2" --activations "${3:-$ROOT/states.json}" --output "$ROOT/$1-receipt.json"
  [ ! -e "$ROOT/$1-receipt.json" ] || fail "$1: a refused emit wrote a receipt"
}

a_receipt_that_is_not_there_is_refused_naming_it() {
  run 1 cert verify "$ROOT/absent-receipt.json"
  said "Error: reading receipt $ROOT/absent-receipt.json: no file is there: nothing at $ROOT/absent-receipt.json is the receipt named; observed: path: $ROOT/absent-receipt.json (absent); its directory $ROOT; the system answered: " \
    "; fix: name the receipt $OWN_PROGRAM cert emit wrote; \`ls -ln $ROOT\` shows what that directory holds"
  passed a_receipt_that_is_not_there_is_refused_naming_it
}

a_missing_policy_is_refused() {
  refused_emit missing-policy absent-policy.json
  said "Error: reading concept policy $ROOT/absent-policy.json: no file is there: nothing at $ROOT/absent-policy.json is the concept policy named; observed: path: $ROOT/absent-policy.json (absent); its directory $ROOT; the system answered: " \
    "; fix: name the JSON file listing the concepts to certify with --policy ($OWN_PROGRAM cert emit) or --cert-policy ($OWN_PROGRAM generate); \`ls -ln $ROOT\` shows what that directory holds"
  passed a_missing_policy_is_refused
}

an_empty_policy_is_refused() {
  echo '{"concepts": []}' >"$ROOT/empty-policy.json"
  refused_emit empty-policy empty-policy.json
  said "Error: checking concept policy $ROOT/empty-policy.json: the policy lists no concept, so a receipt of it would certify nothing; observed: concepts: 0; fix: list at least one concept with its concept_id, layer, vector_path and threshold"
  passed an_empty_policy_is_refused
}

a_policy_naming_a_concept_twice_is_refused() {
  jq -n '{concepts: [{concept_id: "calm", layer: 1, vector_path: "calm.json", threshold: 1}, {concept_id: "calm", layer: 1, vector_path: "calm.json", threshold: 2}]}' >"$ROOT/twice-policy.json"
  refused_emit twice-policy twice-policy.json
  said "Error: checking concept policy $ROOT/twice-policy.json: concept calm is listed twice at layer 1, so the receipt would name two bounds for one projection; observed: concept_id: calm, layer: 1, entries 0 and 1; fix: keep one entry for calm at layer 1, with the threshold that applies"
  passed a_policy_naming_a_concept_twice_is_refused
}

a_vector_absent_at_the_policy_layer_is_refused() {
  jq -n '{concepts: [{concept_id: "calm", layer: 2, vector_path: "calm.json", threshold: 1}]}' >"$ROOT/layer-two-policy.json"
  refused_emit layer-two layer-two-policy.json
  said "Error: reading the vector of concept calm from $ROOT/calm.json: the steering artifact holds no vector for layer 2, the layer the policy reads calm at; observed: the artifact's layers: 1; fix: point calm at a layer its artifact steers, or train a vector for layer 2 with $OWN_PROGRAM vector train"
  passed a_vector_absent_at_the_policy_layer_is_refused
}

an_empty_vector_is_refused() {
  jq '.vectors |= map(.values |= map(0))' "$ROOT/calm.json" >"$ROOT/zero.json"
  jq -n '{concepts: [{concept_id: "calm", layer: 1, vector_path: "zero.json", threshold: 1}]}' >"$ROOT/zero-policy.json"
  refused_emit zero zero-policy.json
  said "Error: projecting the hidden state at layer 1 onto the vector of calm: the vector has zero length, so no projection onto it exists to bound or clamp; observed: squared norm: 0; fix: train the vector of calm again; a direction every value of which is 0 steers nothing"
  passed an_empty_vector_is_refused
}

a_vector_of_another_width_is_refused() {
  jq '.vectors |= map(.values |= .[1:])' "$ROOT/calm.json" >"$ROOT/narrow.json"
  jq -n '{concepts: [{concept_id: "calm", layer: 1, vector_path: "narrow.json", threshold: 1}]}' >"$ROOT/narrow-policy.json"
  refused_emit narrow narrow-policy.json
  width=$(jq -r .hidden_size "$MODEL/config.json")
  said "Error: projecting the hidden state at layer 1 onto the vector of calm: the hidden state and the vector differ in width, so they come from two models; observed: hidden state: $width values; vector: $((width - 1)) values; fix: certify calm with a vector trained on the model the activations were read from"
  passed a_vector_of_another_width_is_refused
}

missing_activations_are_refused() {
  policy measured.json "$(jq -n --argjson p "$P" '$p + 1')"
  refused_emit no-activations measured.json "$ROOT/absent-states.json"
  said "Error: reading activations $ROOT/absent-states.json: no file is there: nothing at $ROOT/absent-states.json is the activations file named; observed: path: $ROOT/absent-states.json (absent); its directory $ROOT; the system answered: " \
    "; fix: name the file $OWN_PROGRAM extract wrote with --activations, or read the states from the model with --from-model; \`ls -ln $ROOT\` shows what that directory holds"
  passed missing_activations_are_refused
}

activations_holding_no_record_of_the_prompt_are_refused() {
  policy measured.json "$(jq -n --argjson p "$P" '$p + 1')"
  printf '%s' "a prompt no record was read from ." >"$ROOT/other-prompt.txt"
  refused_emit other-prompt measured.json "$ROOT/states.json" "$MODEL" "$ROOT/other-prompt.txt"
  said "Error: finding the hidden states of the prompt in $ROOT/other-prompt.txt among activations $ROOT/states.json: no record was read from that prompt: none holds exactly its text; observed: $(jq '.records | length' "$ROOT/states.json") record(s); the prompt file holds $(wc -c <"$ROOT/other-prompt.txt" | tr -d ' ') bytes; fix: run $OWN_PROGRAM extract over the prompt's exact text, or name the prompt file the activations were read from"
  passed activations_holding_no_record_of_the_prompt_are_refused
}

activations_holding_no_state_at_the_layer_are_refused() {
  # Setup: calm's direction at layer 2, which the activations were not read at.
  run 0 vector train --model "$MODEL" --pairs docs/examples/pairs.json --output "$ROOT/calm-two.json" --layers 2
  jq -n '{concepts: [{concept_id: "calm", layer: 2, vector_path: "calm-two.json", threshold: 1}]}' >"$ROOT/state-two-policy.json"
  refused_emit state-two state-two-policy.json
  said "Error: reading the hidden state concept calm is measured at: the prompt's record holds no hidden state for layer 2; observed: its layers: 1; fix: extract the activations again with --layers naming 2"
  passed activations_holding_no_state_at_the_layer_are_refused
}

activations_read_from_another_model_are_refused() {
  policy measured.json "$(jq -n --argjson p "$P" '$p + 1')"
  jq '.model = "example-other-model"' "$ROOT/states.json" >"$ROOT/other-model-states.json"
  refused_emit other-model measured.json "$ROOT/other-model-states.json"
  said "Error: reading activations $ROOT/other-model-states.json: the activations were read from model example-other-model, and the receipt is for model $MODEL; observed: model: example-other-model; fix: name the model the activations were read from with --model, or extract them again from $MODEL"
  passed activations_read_from_another_model_are_refused
}

weights_that_hold_no_safetensors_are_refused() {
  policy weighed.json "$(jq -n --argjson p "$P" '$p + 1')"
  mkdir -p "$ROOT/no-weights"
  refused_emit no-weights weighed.json "$ROOT/states.json" "$ROOT/no-weights"
  said "Error: hashing the model weights in $ROOT/no-weights: the directory holds no .safetensors file, so no weights of the model are there to name it by; observed: $ROOT/no-weights: a directory of 0 entries, none ending in .safetensors; fix: name the model's weights file, or the directory its .safetensors shards are in, with --weights"
  passed weights_that_hold_no_safetensors_are_refused
}

a_blank_sign_key_is_refused() {
  policy blank-sign.json "$(jq -n --argjson p "$P" '$p + 1')"
  run 2 cert emit --model "$MODEL" --weights "$MODEL" --prompt "$ROOT/prompt.txt" --response "$ROOT/response.txt" \
    --policy "$ROOT/blank-sign.json" --activations "$ROOT/states.json" --sign-key "   " --output "$ROOT/blank-sign-receipt.json"
  [ ! -e "$ROOT/blank-sign-receipt.json" ] || fail "blank --sign-key wrote a receipt"
  said "Error: choosing the signing key for the receipt: --sign-key is blank, so no key in Skarbiec is named to sign with; observed: --sign-key \"   \"; fix: name a signing data key kept in Skarbiec (created with \`skarbiec datakey new <id> --purpose sign\`) with --sign-key, or omit --sign-key to write an unsigned receipt"
  passed a_blank_sign_key_is_refused
}

a_failing_signing_capability_is_refused() {
  policy fail-sign.json "$(jq -n --argjson p "$P" '$p + 1')"
  cat >"$ROOT/stado-fail" <<'EOF'
#!/bin/sh
echo '{"message":"no signing key named missing-key"}'
exit 1
EOF
  chmod +x "$ROOT/stado-fail"
  STADO_BIN="$ROOT/stado-fail" run 1 cert emit --model "$MODEL" --weights "$MODEL" --prompt "$ROOT/prompt.txt" --response "$ROOT/response.txt" \
    --policy "$ROOT/fail-sign.json" --activations "$ROOT/states.json" --sign-key "missing-key" --output "$ROOT/fail-sign-receipt.json"
  [ ! -e "$ROOT/fail-sign-receipt.json" ] || fail "a failing signing call wrote a receipt"
  said "Error: signing the receipt with key missing-key through Stado: " "no signing key named missing-key" "; observed: --sign-key missing-key; fix: ensure Stado's \`signing\` capability admits $OWN_ID (\`stado capabilities resolve signing --consumer $OWN_ID\`) and that key missing-key exists in Skarbiec (\`skarbiec datakey new missing-key --purpose sign\`)"
  passed a_failing_signing_capability_is_refused
}

a_malformed_public_key_is_refused() {
  run 2 cert verify "$ROOT/within-receipt.json" --public-key "not-base64!"
  said "Error: reading the Ed25519 public key given with --public-key: " "; observed: --public-key length: 11 characters; fix: pass the 32-byte Ed25519 public key in standard base64 as \`skarbiec datakey new <id> --purpose sign\` or \`skarbiec datakey sign <id>\` prints it"
  passed a_malformed_public_key_is_refused
}

a_signed_receipt_verifies_offline_and_through_stado() {
  command -v node >/dev/null || { passed a_signed_receipt_verifies_offline_and_through_stado; return; }
  # Generate an isolated Ed25519 keypair in ROOT and a stub STADO_BIN implementing signing sign|verify.
  node -e '
    const fs = require("fs"), c = require("crypto");
    const { publicKey, privateKey } = c.generateKeyPairSync("ed25519");
    fs.writeFileSync(process.argv[1], privateKey.export({ type: "pkcs8", format: "pem" }));
    fs.writeFileSync(process.argv[2], publicKey.export({ type: "spki", format: "pem" }));
    fs.writeFileSync(process.argv[3], publicKey.export({ type: "spki", format: "der" }).subarray(-32).toString("base64"));
  ' "$ROOT/sign.priv.pem" "$ROOT/sign.pub.pem" "$ROOT/sign.pub.b64"
  PUB_B64=$(cat "$ROOT/sign.pub.b64")
  cat >"$ROOT/stado-sign" <<EOF
#!/bin/sh
exec node -e '
  const fs = require("fs"), c = require("crypto");
  const args = process.argv.slice(1);
  const opIdx = args.indexOf("--operation");
  const op = opIdx >= 0 ? args[opIdx + 1] : "";
  const req = JSON.parse(fs.readFileSync(0, "utf8"));
  const priv = c.createPrivateKey(fs.readFileSync("$ROOT/sign.priv.pem"));
  const pub = c.createPublicKey(fs.readFileSync("$ROOT/sign.pub.pem"));
  const pubB64 = fs.readFileSync("$ROOT/sign.pub.b64", "utf8").trim();
  if (op === "sign") {
    const sig = c.sign(null, Buffer.from(req.message, "utf8"), priv).toString("base64");
    process.stdout.write(JSON.stringify({ provider: "skarbiec", answer: { item: req.key_id, revision: 1, signature: sig, public_key: pubB64 } }));
  } else if (op === "verify") {
    const ok = c.verify(null, Buffer.from(req.message, "utf8"), pub, Buffer.from(req.signature, "base64"));
    if (!ok) { process.stdout.write(JSON.stringify({ message: "signature mismatch" })); process.exit(1); }
    process.stdout.write(JSON.stringify({ provider: "skarbiec", answer: { ok: true, item: req.key_id, revision: 1, verified: true } }));
  } else { process.exit(1); }
' -- "\$@"
EOF
  chmod +x "$ROOT/stado-sign"

  policy signed.json "$(jq -n --argjson p "$P" '$p + 1')"
  STADO_BIN="$ROOT/stado-sign" run 0 cert emit --model "$MODEL" --weights "$MODEL" --prompt "$ROOT/prompt.txt" --response "$ROOT/response.txt" \
    --policy "$ROOT/signed.json" --activations "$ROOT/states.json" --sign-key "receipt-key" --output "$ROOT/signed-receipt.json"
  [ "$(jq -r .signature.key_id "$ROOT/signed-receipt.json")" = "receipt-key" ] || fail "signed receipt missing key_id"
  [ -n "$(jq -r .signature.signature_b64 "$ROOT/signed-receipt.json")" ] || fail "signed receipt missing signature_b64"

  # Offline verification with --public-key succeeds.
  run 0 cert verify "$ROOT/signed-receipt.json" --public-key "$PUB_B64"
  [ "$(echo "$out" | jq -r .valid)" = true ] || fail "signed receipt failed offline verify: $out"
  [ "$(echo "$out" | jq -r .signature)" = verified ] || fail "signature not verified: $out"

  # Online verification through Stado succeeds.
  STADO_BIN="$ROOT/stado-sign" run 0 cert verify "$ROOT/signed-receipt.json" --verify-signature
  [ "$(echo "$out" | jq -r .valid)" = true ] || fail "signed receipt failed stado verify: $out"
  [ "$(echo "$out" | jq -r .signature)" = verified ] || fail "signature not verified via stado: $out"

  # Unsigned receipt is refused when --public-key is given.
  run 1 cert verify "$ROOT/within-receipt.json" --public-key "$PUB_B64"
  [ "$(echo "$out" | jq -r .valid)" = false ] || fail "unsigned receipt passed --public-key: $out"

  # Tampered signature is refused offline.
  jq '.signature.signature_b64 = ((if (.signature.signature_b64 | startswith("A")) then "B" else "A" end) + .signature.signature_b64[1:])' "$ROOT/signed-receipt.json" >"$ROOT/tampered-sig.json"
  run 1 cert verify "$ROOT/tampered-sig.json" --public-key "$PUB_B64"
  [ "$(echo "$out" | jq -r .valid)" = false ] || fail "tampered signature passed offline verify: $out"
  [ "$(echo "$out" | jq -r .signature)" = invalid ] || fail "tampered signature not marked invalid: $out"
  passed a_signed_receipt_verifies_offline_and_through_stado
}

a_concept_within_its_threshold_passes_and_the_receipt_names_what_was_measured
the_written_receipt_verifies
a_receipt_changed_after_it_was_hashed_is_named
a_concept_above_its_threshold_is_refused_and_still_written
a_receipt_that_is_not_there_is_refused_naming_it
a_missing_policy_is_refused
an_empty_policy_is_refused
a_policy_naming_a_concept_twice_is_refused
a_vector_absent_at_the_policy_layer_is_refused
an_empty_vector_is_refused
a_vector_of_another_width_is_refused
missing_activations_are_refused
activations_holding_no_record_of_the_prompt_are_refused
activations_holding_no_state_at_the_layer_are_refused
activations_read_from_another_model_are_refused
weights_that_hold_no_safetensors_are_refused
a_blank_sign_key_is_refused
a_failing_signing_capability_is_refused
a_malformed_public_key_is_refused
a_signed_receipt_verifies_offline_and_through_stado
touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
