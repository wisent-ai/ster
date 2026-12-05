#!/bin/sh
# Real test of a certified generation, `<program> generate --cert-policy`
# (`<program>.cert.clamp`, docs/guide/cert.md), through the built binary on the
# four-layer fixture tests/runtime/harness.sh writes. The concept `calm` is a
# steering artifact `vector train` trains at layer 1 from docs/examples/pairs.json
# (setup); its threshold is set far above any projection the fixture reaches,
# so the verdict is a pass:
# - the generation writes its receipt, and `cert verify` (read back) finds it
#   valid, its verdict pass or steered_pass;
# - --precision f16, which keeps fewer significant bits than the receipt's bound
#   is checked to, and --precision q8, whose states the named weights do not
#   compute, are refused before any weight is read;
# - one half of the prawda proof (--spec-sha256 without --certificate-sha256)
#   is refused;
# - weights whose states are not finite (the fixture with the first value of
#   its weights' data written as a NaN) are refused naming the layer.
# No refusal writes a receipt.
#
# Usage: tests/cert/clamp.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=cert-clamp . "$(dirname "$0")/../runtime/harness.sh"

PROMPT_TEXT="the sea is calm and quiet tonight ."
# Setup: the concept's direction, and a policy holding it far above the fixture's states.
run 0 vector train --model "$MODEL" --pairs docs/examples/pairs.json --output "$ROOT/calm.json" --layers 1
jq -n '{concepts: [{concept_id: "calm", layer: 1, vector_path: "calm.json", threshold: 1000000}]}' >"$ROOT/policy.json"

# certified EXPECTED RECEIPT [FLAG VALUE]...: a certified generation of the prompt.
certified() {
  expected=$1
  receipt=$2
  shift 2
  run "$expected" generate --model "$MODEL" --chat-template off --prompt "$PROMPT_TEXT" --max-new-tokens 3 \
    --temperature 0 --seed 1 --cert-policy "$ROOT/policy.json" --cert-output "$ROOT/$receipt" "$@"
}

a_certified_generation_writes_a_receipt_that_verifies() {
  certified 0 receipt.json
  [ -f "$ROOT/receipt.json" ] || fail "the generation wrote no receipt"
  # Read back: the receipt, as cert verify reads it.
  run 0 cert verify "$ROOT/receipt.json"
  [ "$(echo "$out" | jq -r .valid)" = true ] || fail "the written receipt is not valid: $out"
  case "$(jq -r .verdict "$ROOT/receipt.json")" in pass | steered_pass) ;; *) fail "the verdict is not a pass: $(cat "$ROOT/receipt.json")" ;; esac
  passed a_certified_generation_writes_a_receipt_that_verifies
}

a_clamp_at_a_narrower_precision_is_refused() {
  certified 1 f16-receipt.json --precision f16
  said "clamping the hidden states of a generation at --precision f16: the clamped state is written back into the residual stream at f16, which keeps 11 significant bits of each value"
  [ ! -e "$ROOT/f16-receipt.json" ] || fail "a refused clamp wrote a receipt"
  passed a_clamp_at_a_narrower_precision_is_refused
}

a_clamp_on_quantized_weights_is_refused() {
  certified 1 q8-receipt.json --precision q8
  said "clamping the hidden states of a generation at --precision q8: --precision q8 computes every state with the projections' weights quantized, and a receipt names the checkpoint's own weights"
  [ ! -e "$ROOT/q8-receipt.json" ] || fail "a refused clamp wrote a receipt"
  passed a_clamp_on_quantized_weights_is_refused
}

half_a_prawda_proof_is_refused() {
  certified 1 half-receipt.json --spec-sha256 "$(printf 'example spec' | shasum -a 256 | cut -d' ' -f1)"
  said "taking the prawda proof of concept_projection_clamp_v1: "
  said "pass --spec-sha256 and --certificate-sha256 as"
  [ ! -e "$ROOT/half-receipt.json" ] || fail "a refused clamp wrote a receipt"
  passed half_a_prawda_proof_is_refused
}

states_that_are_not_finite_are_refused() {
  cp -R "$MODEL" "$ROOT/unfinite"
  weights=$(find "$ROOT/unfinite" -name '*.safetensors' | head -n 1)
  # A safetensors file opens with its header's length, a little-endian u64
  # (https://huggingface.co/docs/safetensors/index#format), then the header,
  # then the tensors' data; four bytes of ones are a NaN in F32, F16 or BF16.
  header=$(od -An -tu8 -N8 "$weights" | tr -d ' ')
  printf '\377\377\377\377' | dd of="$weights" bs=1 seek=$((8 + header)) conv=notrunc 2>/dev/null
  run 1 generate --model "$ROOT/unfinite" --chat-template off --prompt "$PROMPT_TEXT" --max-new-tokens 3 \
    --temperature 0 --seed 1 --cert-policy "$ROOT/policy.json" --cert-output "$ROOT/unfinite-receipt.json"
  said "reading the hidden state at layer 1: value "
  said "of the state is not a finite number, so no projection of it is a number"
  [ ! -e "$ROOT/unfinite-receipt.json" ] || fail "a refused clamp wrote a receipt"
  passed states_that_are_not_finite_are_refused
}

a_certified_generation_writes_a_receipt_that_verifies
a_clamp_at_a_narrower_precision_is_refused
a_clamp_on_quantized_weights_is_refused
half_a_prawda_proof_is_refused
states_that_are_not_finite_are_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
