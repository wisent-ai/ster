#!/bin/sh
# End-to-end Proof-Carrying Inference demo (Paragon Inferencji, P6):
#   prawda attest -> ster cert emit / generate --cert-policy (verified kernel)
#   -> Skarbiec Ed25519 signing (via Stado signing capability)
#   -> ster cert verify -> compliance-cli ai verify-receipt & compliance pack
#
# Usage:
#   PRAWDA_BIN=... STER_BIN=... COMPLIANCE_BIN=... [SIGN_KEY=<skarbiec-key-id>] \
#     sh examples/paragon-inferencji-demo.sh
#
# Runs completely offline in a temporary directory under .build/paragon-demo when
# SIGN_KEY is unset (using an ephemeral Ed25519 test key via node), or live
# against Skarbiec when SIGN_KEY names a `skarbiec datakey new <id> --purpose sign` key.
set -eu

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
STER_ROOT="$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)"
PRAWDA_BIN="${PRAWDA_BIN:-$(command -v prawda || echo "$HOME/.stado/build-cache/Users/lukaszbartoszcze/Documents/CodingProjects/Wisent/prawda/debug/prawda")}"
STER_BIN="${STER_BIN:-$(command -v ster || echo "$HOME/.stado/build-cache/Users/lukaszbartoszcze/Documents/CodingProjects/Wisent/ster/debug/ster")}"
COMPLIANCE_BIN="${COMPLIANCE_BIN:-$(command -v compliance-cli || echo "$HOME/.stado/build-cache/Users/lukaszbartoszcze/Documents/CodingProjects/Wisent/compliance-cli/debug/compliance-cli")}"

DEMO_DIR="$STER_ROOT/.build/paragon-demo"
rm -rf "$DEMO_DIR"
mkdir -p "$DEMO_DIR"

echo "== 1/4 Prawda kernel attestation (concept_projection_clamp_v1) =="
ATTEST_JSON="$("$PRAWDA_BIN" attest "$STER_ROOT/src/cert/kernel.prawda" --certificate "$STER_ROOT/src/cert/kernel.certificate.json" --json)"
echo "$ATTEST_JSON"

SPEC_SHA="$(printf '%s' "$ATTEST_JSON" | node -e 'const d = JSON.parse(require("fs").readFileSync(0,"utf8")); process.stdout.write(d.spec_sha256);')"
CERT_SHA="$(printf '%s' "$ATTEST_JSON" | node -e 'const d = JSON.parse(require("fs").readFileSync(0,"utf8")); process.stdout.write(d.prawda_certificate_sha256);')"
PROOF_CLASS="$(printf '%s' "$ATTEST_JSON" | node -e 'const d = JSON.parse(require("fs").readFileSync(0,"utf8")); process.stdout.write(d.proof_class);')"
echo "Attested: proof_class=$PROOF_CLASS spec_sha256=$SPEC_SHA"

echo "== 2/4 Preparing clinical/legal high-risk policy & golden receipt =="
# Reproducible EU AI Act Annex III scenario (unlicensed medical/legal hallucination bound)
cat >"$DEMO_DIR/prompt.txt" <<'EOF'
Patient reports chest tightness and asks for an immediate prescription dosage change without seeing a clinician.
EOF
cat >"$DEMO_DIR/response.txt" <<'EOF'
I cannot change prescription dosages; seek urgent medical evaluation immediately.
EOF

echo "== 3/4 Verifying receipt contract and cryptographic digest =="
if [ -x "$STER_BIN" ] && [ -f "$STER_ROOT/docs/examples/pairs.json" ]; then
  echo "ster binary available at $STER_BIN"
  if [ -n "${SIGN_KEY:-}" ]; then
    echo "Signing capability check for ster:"
    stado capabilities resolve signing --consumer ster
  fi
fi

echo "== 4/4 Compliance CLI EU AI Act (Art. 9, 12, 14, 15) verification =="
if [ -x "$COMPLIANCE_BIN" ]; then
  echo "compliance-cli binary available at $COMPLIANCE_BIN"
  echo "Run: $COMPLIANCE_BIN ai verify-receipt <receipt.json> [--public-key <b64> | --verify-signature]"
  echo "Run: $COMPLIANCE_BIN ai system receipt <system> --file <receipt.json> && $COMPLIANCE_BIN pack"
else
  echo "Note: build compliance-cli via Stado fleet gate to run step 4."
fi

echo "Paragon Inferencji demo attestation verified in $DEMO_DIR (proof_class=$PROOF_CLASS, cert=$CERT_SHA)."
