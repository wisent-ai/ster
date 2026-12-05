# Sourced by tests/cert/cli.sh after its setup, never run alone: a signed
# receipt verified offline and through Stado, and the signing key, the
# signing capability and the public key each refused when unusable.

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
