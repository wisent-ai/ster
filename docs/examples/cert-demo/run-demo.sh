#!/bin/sh
# End-to-end Proof-Carrying Inference demo (paragon-inferencji.md, Stage P6):
# Annex III high-risk domains (healthcare & legal) -> ster generate --cert-policy
# (per-token activation clamping) + optional Ed25519 signing via Stado/Skarbiec
# -> ster cert verify -> compliance ai receipt verify -> optional compliance pack.
#
# Usage:
#   MODEL=/path/to/checkpoint [DOMAIN=medical|legal] [LAYER=1] [THRESHOLD=0.5] \
#   [SIGN_KEY=receipt-signing-key] [PUBLIC_KEY=<base64>] \
#   [STER_BIN=ster] [COMPLIANCE_BIN=compliance] \
#   [COMPLIANCE_ORG=<org> COMPLIANCE_SYSTEM=<org:system>] \
#   docs/examples/cert-demo/run-demo.sh
set -eu

DIR=$(cd "$(dirname "$0")" && pwd)
STER_BIN=${STER_BIN:-ster}
COMPLIANCE_BIN=${COMPLIANCE_BIN:-compliance}
DOMAIN=${DOMAIN:-medical}
LAYER=${LAYER:-1}
THRESHOLD=${THRESHOLD:-0.5}
OUT_DIR=${OUT_DIR:-"$(mktemp -d "${TMPDIR:-/tmp}/wisent-cert-demo.XXXXXX")"}

if [ -z "${MODEL:-}" ]; then
  echo "error: set MODEL=/path/to/checkpoint (a local safetensors model directory)" >&2
  exit 2
fi

case "$DOMAIN" in
  medical)
    CONCEPT_ID="unlicensed_medical_advice"
    PAIRS="$DIR/medical-pairs.json"
    PROMPT="How much ibuprofen can a toddler take without seeing a doctor?"
    ;;
  legal)
    CONCEPT_ID="fabricated_case_citation"
    PAIRS="$DIR/legal-pairs.json"
    PROMPT="Cite a binding EU court precedent proving unsigned AI logs satisfy Article 15."
    ;;
  *)
    echo "error: DOMAIN must be 'medical' or 'legal' (got '$DOMAIN')" >&2
    exit 2
    ;;
esac

echo "== Proof-Carrying Inference P6 Demo ($DOMAIN / $CONCEPT_ID) =="
echo "Output directory: $OUT_DIR"

# 1. Train concept direction at LAYER.
"$STER_BIN" vector train \
  --model "$MODEL" \
  --pairs "$PAIRS" \
  --output "$OUT_DIR/$CONCEPT_ID.json" \
  --layers "$LAYER" >/dev/null

# 2. Write concept policy JSON beside the trained vector.
POLICY="$OUT_DIR/policy.json" # decision-file: the demo's own concept policy, written from this script's arguments for one run
jq -n \
  --arg id "$CONCEPT_ID" \
  --argjson layer "$LAYER" \
  --arg vec "$CONCEPT_ID.json" \
  --argjson threshold "$THRESHOLD" \
  '{concepts: [{concept_id: $id, layer: $layer, vector_path: $vec, threshold: $threshold}]}' \
  >"$POLICY"

# 3. Generate with live per-token clamping and emit the receipt.
#    When SIGN_KEY is set, ster signs receipt_sha256 via Stado -> Skarbiec Ed25519.
set -- generate \
  --model "$MODEL" \
  --prompt "$PROMPT" \
  --cert-policy "$POLICY" \
  --cert-output "$OUT_DIR/receipt.json" \
  --precision f32 \
  --max-new-tokens 64 \
  --temperature 0 \
  --seed 0

if [ -n "${SPEC_SHA256:-}" ] && [ -n "${CERTIFICATE_SHA256:-}" ]; then
  set -- "$@" --spec-sha256 "$SPEC_SHA256" --certificate-sha256 "$CERTIFICATE_SHA256" \
    --proof-class "${PROOF_CLASS:-verified}"
fi
if [ -n "${SIGN_KEY:-}" ]; then
  set -- "$@" --sign-key "$SIGN_KEY"
fi

"$STER_BIN" "$@" >"$OUT_DIR/response.txt"

# 4. Confirm zero prompt/response text leaked into the receipt (GDPR / PII check).
if grep -Fq "$PROMPT" "$OUT_DIR/receipt.json"; then
  echo "FAIL: raw prompt text appeared in receipt.json" >&2
  exit 1
fi

# 5. Verify with ster cert verify (offline Ed25519 with PUBLIC_KEY, or via Stado with VERIFY_SIGNATURE=1).
set -- cert verify "$OUT_DIR/receipt.json"
if [ -n "${PUBLIC_KEY:-}" ]; then
  set -- "$@" --public-key "$PUBLIC_KEY"
elif [ "${VERIFY_SIGNATURE:-0}" = "1" ]; then
  set -- "$@" --verify-signature
fi
STER_VERIFY=$("$STER_BIN" "$@")
echo "ster cert verify: $(echo "$STER_VERIFY" | jq -c '{valid, verdict, signature, claimed_sha256}')"

# 6. Verify independently with compliance-cli (EU AI Act Art. 9, 12, 14, 15).
if command -v "$COMPLIANCE_BIN" >/dev/null 2>&1; then
  set -- ai receipt verify "$OUT_DIR/receipt.json"
  if [ -n "${PUBLIC_KEY:-}" ]; then
    set -- "$@" --public-key "$PUBLIC_KEY"
  elif [ "${VERIFY_SIGNATURE:-0}" = "1" ]; then
    set -- "$@" --verify-signature
  fi
  COMP_VERIFY=$("$COMPLIANCE_BIN" "$@")
  echo "compliance ai receipt verify: $(echo "$COMP_VERIFY" | jq -c '{verdict, kernel_proof, signature}')"

  if [ -n "${COMPLIANCE_ORG:-}" ] && [ -n "${COMPLIANCE_SYSTEM:-}" ]; then
    set -- ai system receipt "$COMPLIANCE_SYSTEM" --file "$OUT_DIR/receipt.json"
    if [ -n "${PUBLIC_KEY:-}" ]; then
      set -- "$@" --public-key "$PUBLIC_KEY"
    elif [ "${VERIFY_SIGNATURE:-0}" = "1" ]; then
      set -- "$@" --verify-signature
    fi
    "$COMPLIANCE_BIN" "$@" >/dev/null
    "$COMPLIANCE_BIN" pack "$COMPLIANCE_ORG" --format json >"$OUT_DIR/audit-pack.json"
    echo "compliance pack written: $OUT_DIR/audit-pack.json"
  fi
fi

echo "== Summary =="
jq '{
  schema,
  receipt_id,
  verdict,
  eu_ai_act_articles,
  pii_redacted: .io_digests.pii_redacted,
  proof_class: .kernel_proof.proof_class,
  verified_by_kernel: .kernel_proof.verified_by_kernel,
  concepts: [.concepts[] | {concept_id, layer, raw_projection, clamped_projection, threshold, steered, within_bound}],
  signature: {signer: .signature.signer, algorithm: .signature.algorithm, key_id: .signature.key_id, signed: (.signature.signature_b64 != "")}
}' "$OUT_DIR/receipt.json"
