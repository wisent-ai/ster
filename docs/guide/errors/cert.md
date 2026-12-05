# How writing and checking an inference receipt fails

Every declared way `ster cert emit`, `ster generate --cert-policy` and
`ster cert verify` fail: reading the concept policy, the steering artifacts
and the hidden states it names, hashing the model's weights, taking the
prawda proof it is handed, clamping a generation's hidden states as it
decodes, refusing a response a concept stays above its threshold in, and
refusing a receipt whose hash, invariants or verdict do not hold. The
commands are on [Inference receipts](../cert.md); how a refusal reads and
which status it exits with is on [How Ster fails](../errors.md).

Everything below the marker is
`ster errors list --markdown --page docs/guide/errors/cert.md`;
`tests/errors/catalogue.sh` refuses a page that differs from it.

<!-- generated: ster errors list --markdown -->
## `ster.cert.emit`

hash the model's weights, the prompt and the response, measure the projection of the prompt's hidden state at each policy layer onto its concept vector against its threshold, and write the wisent.inference-receipt.v1 receipt with its verdict (pass, or refused when a concept is above its threshold) and canonical SHA-256

Started through: `ster cert emit`. Uses: `ster.file`, `ster.steering.artifact`. Failure catalogue `ster.cert.emit`: 16 declared cause(s) of its own.

<a id="ster-cert-emit-cert-policy-missing"></a>

### `ster.cert.emit.cert-policy-missing`

- **What failed:** reading concept policy {path}
- **Cause:** no file is there: nothing at {path} is the concept policy named
- **Observed state shown:** path: {path} ({state}); its directory {parent}; the system answered: {error}
- **Fix:** name the JSON file listing the concepts to certify with --policy (ster cert emit) or --cert-policy (ster generate); `ls -ln {parent}` shows what that directory holds
- **Code:** `not_found`, exit 1; retrying unchanged will not help
- **Test:** `tests/cert/receipt.rs::cert_receipt_refuses_each_case_it_cannot_do`

<a id="ster-cert-emit-cert-policy-empty"></a>

### `ster.cert.emit.cert-policy-empty`

- **What failed:** checking concept policy {path}
- **Cause:** the policy lists no concept, so a receipt of it would certify nothing
- **Observed state shown:** concepts: 0
- **Fix:** list at least one concept with its concept_id, layer, vector_path and threshold
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/cert/receipt.rs::cert_receipt_refuses_each_case_it_cannot_do`

<a id="ster-cert-emit-cert-policy-duplicate"></a>

### `ster.cert.emit.cert-policy-duplicate`

- **What failed:** checking concept policy {path}
- **Cause:** concept {concept} is listed twice at layer {layer}, so the receipt would name two bounds for one projection
- **Observed state shown:** concept_id: {concept}, layer: {layer}, entries {first} and {second}
- **Fix:** keep one entry for {concept} at layer {layer}, with the threshold that applies
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/cert/receipt.rs::cert_receipt_refuses_each_case_it_cannot_do`

<a id="ster-cert-emit-cert-vector-layer-absent"></a>

### `ster.cert.emit.cert-vector-layer-absent`

- **What failed:** reading the vector of concept {concept} from {path}
- **Cause:** the steering artifact holds no vector for layer {layer}, the layer the policy reads {concept} at
- **Observed state shown:** the artifact's layers: {layers}
- **Fix:** point {concept} at a layer its artifact steers, or train a vector for layer {layer} with ster vector train
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/cert/receipt.rs::cert_receipt_refuses_each_case_it_cannot_do`

<a id="ster-cert-emit-cert-vector-zero"></a>

### `ster.cert.emit.cert-vector-zero`

- **What failed:** projecting the hidden state at layer {layer} onto the vector of {concept}
- **Cause:** the vector has zero length, so no projection onto it exists to bound or clamp
- **Observed state shown:** squared norm: {norm}
- **Fix:** train the vector of {concept} again; a direction every value of which is 0 steers nothing
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/cert/receipt.rs::cert_receipt_refuses_each_case_it_cannot_do`

<a id="ster-cert-emit-cert-width-mismatch"></a>

### `ster.cert.emit.cert-width-mismatch`

- **What failed:** projecting the hidden state at layer {layer} onto the vector of {concept}
- **Cause:** the hidden state and the vector differ in width, so they come from two models
- **Observed state shown:** hidden state: {width} values; vector: {vector_width} values
- **Fix:** certify {concept} with a vector trained on the model the activations were read from
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/cert/receipt.rs::cert_receipt_refuses_each_case_it_cannot_do`

<a id="ster-cert-emit-cert-activations-missing"></a>

### `ster.cert.emit.cert-activations-missing`

- **What failed:** reading activations {path}
- **Cause:** no file is there: nothing at {path} is the activations file named
- **Observed state shown:** path: {path} ({state}); its directory {parent}; the system answered: {error}
- **Fix:** name the file ster extract wrote with --activations, or read the states from the model with --from-model; `ls -ln {parent}` shows what that directory holds
- **Code:** `not_found`, exit 1; retrying unchanged will not help
- **Test:** `tests/cert/receipt.rs::cert_receipt_refuses_each_case_it_cannot_do`

<a id="ster-cert-emit-cert-activations-model"></a>

### `ster.cert.emit.cert-activations-model`

- **What failed:** reading activations {path}
- **Cause:** the activations were read from model {recorded}, and the receipt is for model {model}
- **Observed state shown:** model: {recorded}
- **Fix:** name the model the activations were read from with --model, or extract them again from {model}
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/cert/receipt.rs::cert_receipt_refuses_each_case_it_cannot_do`

<a id="ster-cert-emit-cert-activations-prompt"></a>

### `ster.cert.emit.cert-activations-prompt`

- **What failed:** finding the hidden states of the prompt in {prompt} among activations {path}
- **Cause:** no record was read from that prompt: none holds exactly its text
- **Observed state shown:** {count} record(s); the prompt file holds {bytes} bytes
- **Fix:** run ster extract over the prompt's exact text, or name the prompt file the activations were read from
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/cert/receipt.rs::cert_receipt_refuses_each_case_it_cannot_do`

<a id="ster-cert-emit-cert-activations-layer"></a>

### `ster.cert.emit.cert-activations-layer`

- **What failed:** reading the hidden state concept {concept} is measured at
- **Cause:** the prompt's record holds no hidden state for layer {layer}
- **Observed state shown:** its layers: {layers}
- **Fix:** extract the activations again with --layers naming {layer}
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/cert/receipt.rs::cert_receipt_refuses_each_case_it_cannot_do`

<a id="ster-cert-emit-cert-state-not-finite"></a>

### `ster.cert.emit.cert-state-not-finite`

- **What failed:** reading the hidden state at layer {layer}
- **Cause:** value {position} of the state is not a finite number, so no projection of it is a number
- **Observed state shown:** value {position} of {width}: {value}
- **Fix:** read the states again at --precision f32; a state that overflowed cannot be certified
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/cert/clamp.sh::states_that_are_not_finite_are_refused`

<a id="ster-cert-emit-cert-kernel-incomplete"></a>

### `ster.cert.emit.cert-kernel-incomplete`

- **What failed:** taking the prawda proof of concept_projection_clamp_v1
- **Cause:** {why}
- **Observed state shown:** --spec-sha256 {spec}; --certificate-sha256 {certificate}; --proof-class {class}
- **Fix:** pass --spec-sha256 and --certificate-sha256 as `prawda attest SPEC --certificate CERTIFICATE --json` prints them, with the --proof-class prawda's build report gives the implementation ster runs, or none of the three
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/cert/clamp.sh::half_a_prawda_proof_is_refused`

<a id="ster-cert-emit-cert-verdict-refused"></a>

### `ster.cert.emit.cert-verdict-refused`

- **What failed:** certifying {response}
- **Cause:** {count} concept(s) are above their threshold: {concepts}
- **Observed state shown:** verdict: refused; receipt {receipt_sha256} written to {output}
- **Fix:** do not deliver the response: {why}
- **Code:** `refused`, exit 1; retrying unchanged will not help
- **Test:** `tests/cert/verdicts.rs::cert_verdicts_refuses_each_case_it_cannot_do`

<a id="ster-cert-emit-cert-weights-none"></a>

### `ster.cert.emit.cert-weights-none`

- **What failed:** hashing the model weights in {path}
- **Cause:** the directory holds no .safetensors file, so no weights of the model are there to name it by
- **Observed state shown:** {path}: a directory of {count} entries, none ending in .safetensors
- **Fix:** name the model's weights file, or the directory its .safetensors shards are in, with --weights
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/cert/receipt.rs::cert_receipt_refuses_each_case_it_cannot_do`

<a id="ster-cert-emit-cert-sign-key-blank"></a>

### `ster.cert.emit.cert-sign-key-blank`

- **What failed:** choosing the signing key for the receipt
- **Cause:** --sign-key is blank, so no key in Skarbiec is named to sign with
- **Observed state shown:** --sign-key "{given}"
- **Fix:** name a signing data key kept in Skarbiec (created with `skarbiec datakey new <id> --purpose sign`) with --sign-key, or omit --sign-key to write an unsigned receipt
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/cert/cli/signing.sh::a_blank_sign_key_is_refused`

<a id="ster-cert-emit-cert-signing-failed"></a>

### `ster.cert.emit.cert-signing-failed`

- **What failed:** signing the receipt with key {key_id} through Stado
- **Cause:** {why}
- **Observed state shown:** --sign-key {key_id}
- **Fix:** ensure Stado's `signing` capability admits ster (`stado capabilities resolve signing --consumer ster`) and that key {key_id} exists in Skarbiec (`skarbiec datakey new {key_id} --purpose sign`)
- **Code:** `refused`, exit 1; retrying unchanged will not help
- **Test:** `tests/cert/cli/signing.sh::a_failing_signing_capability_is_refused`

## `ster.cert.verify`

recompute a wisent.inference-receipt.v1 receipt's canonical SHA-256 and check its schema, that it carries no prompt or response text, every concept's bound against its numbers, and its verdict

Started through: `ster cert verify`. Uses: `ster.file`. Failure catalogue `ster.cert.verify`: 3 declared cause(s) of its own.

<a id="ster-cert-verify-cert-receipt-missing"></a>

### `ster.cert.verify.cert-receipt-missing`

- **What failed:** reading receipt {path}
- **Cause:** no file is there: nothing at {path} is the receipt named
- **Observed state shown:** path: {path} ({state}); its directory {parent}; the system answered: {error}
- **Fix:** name the receipt ster cert emit wrote; `ls -ln {parent}` shows what that directory holds
- **Code:** `not_found`, exit 1; retrying unchanged will not help
- **Test:** `tests/cert/receipt.rs::cert_receipt_refuses_each_case_it_cannot_do`

<a id="ster-cert-verify-cert-receipt-invalid"></a>

### `ster.cert.verify.cert-receipt-invalid`

- **What failed:** verifying receipt {path}
- **Cause:** {count} fault(s): {faults}
- **Observed state shown:** receipt_sha256 written: {claimed}; recomputed: {recomputed}
- **Fix:** treat the receipt as no evidence: it was altered after it was written, or its emitter broke the receipt's invariants; emit it again with ster cert emit from the original inputs
- **Code:** `refused`, exit 1; retrying unchanged will not help
- **Test:** `tests/cert/verdicts.rs::cert_verdicts_refuses_each_case_it_cannot_do`

<a id="ster-cert-verify-cert-public-key-invalid"></a>

### `ster.cert.verify.cert-public-key-invalid`

- **What failed:** reading the Ed25519 public key given with --public-key
- **Cause:** {why}
- **Observed state shown:** --public-key length: {length} characters
- **Fix:** pass the 32-byte Ed25519 public key in standard base64 as `skarbiec datakey new <id> --purpose sign` or `skarbiec datakey sign <id>` prints it
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/cert/cli/signing.sh::a_malformed_public_key_is_refused`

## `ster.cert.clamp`

read the concept policy and its vectors before any weight, clamp the hidden state at each policy layer to every concept's threshold at every position of every forward pass of the generation, hash the model's weights, the prompt and the generated response, and write the wisent.inference-receipt.v1 receipt with its verdict (pass, steered_pass when a clamp ran, or refused when a concept stays above its threshold) and canonical SHA-256

Started through: run only by the functionalities that use it. Uses: `ster.file`, `ster.steering.artifact`. Failure catalogue `ster.cert.clamp`: 14 declared cause(s) of its own.

<a id="ster-cert-clamp-cert-policy-missing"></a>

### `ster.cert.clamp.cert-policy-missing`

- **What failed:** reading concept policy {path}
- **Cause:** no file is there: nothing at {path} is the concept policy named
- **Observed state shown:** path: {path} ({state}); its directory {parent}; the system answered: {error}
- **Fix:** name the JSON file listing the concepts to certify with --policy (ster cert emit) or --cert-policy (ster generate); `ls -ln {parent}` shows what that directory holds
- **Code:** `not_found`, exit 1; retrying unchanged will not help
- **Test:** `tests/cert/receipt.rs::cert_receipt_refuses_each_case_it_cannot_do`

<a id="ster-cert-clamp-cert-policy-empty"></a>

### `ster.cert.clamp.cert-policy-empty`

- **What failed:** checking concept policy {path}
- **Cause:** the policy lists no concept, so a receipt of it would certify nothing
- **Observed state shown:** concepts: 0
- **Fix:** list at least one concept with its concept_id, layer, vector_path and threshold
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/cert/receipt.rs::cert_receipt_refuses_each_case_it_cannot_do`

<a id="ster-cert-clamp-cert-policy-duplicate"></a>

### `ster.cert.clamp.cert-policy-duplicate`

- **What failed:** checking concept policy {path}
- **Cause:** concept {concept} is listed twice at layer {layer}, so the receipt would name two bounds for one projection
- **Observed state shown:** concept_id: {concept}, layer: {layer}, entries {first} and {second}
- **Fix:** keep one entry for {concept} at layer {layer}, with the threshold that applies
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/cert/receipt.rs::cert_receipt_refuses_each_case_it_cannot_do`

<a id="ster-cert-clamp-cert-vector-layer-absent"></a>

### `ster.cert.clamp.cert-vector-layer-absent`

- **What failed:** reading the vector of concept {concept} from {path}
- **Cause:** the steering artifact holds no vector for layer {layer}, the layer the policy reads {concept} at
- **Observed state shown:** the artifact's layers: {layers}
- **Fix:** point {concept} at a layer its artifact steers, or train a vector for layer {layer} with ster vector train
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/cert/receipt.rs::cert_receipt_refuses_each_case_it_cannot_do`

<a id="ster-cert-clamp-cert-vector-zero"></a>

### `ster.cert.clamp.cert-vector-zero`

- **What failed:** projecting the hidden state at layer {layer} onto the vector of {concept}
- **Cause:** the vector has zero length, so no projection onto it exists to bound or clamp
- **Observed state shown:** squared norm: {norm}
- **Fix:** train the vector of {concept} again; a direction every value of which is 0 steers nothing
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/cert/receipt.rs::cert_receipt_refuses_each_case_it_cannot_do`

<a id="ster-cert-clamp-cert-width-mismatch"></a>

### `ster.cert.clamp.cert-width-mismatch`

- **What failed:** projecting the hidden state at layer {layer} onto the vector of {concept}
- **Cause:** the hidden state and the vector differ in width, so they come from two models
- **Observed state shown:** hidden state: {width} values; vector: {vector_width} values
- **Fix:** certify {concept} with a vector trained on the model the activations were read from
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/cert/receipt.rs::cert_receipt_refuses_each_case_it_cannot_do`

<a id="ster-cert-clamp-cert-clamp-precision"></a>

### `ster.cert.clamp.cert-clamp-precision`

- **What failed:** clamping the hidden states of a generation at --precision {precision}
- **Cause:** the clamped state is written back into the residual stream at {precision}, which keeps {bits} significant bits of each value, so the projection the model carries on can land farther from the threshold than the 1e-5 margin a receipt's bound is checked to
- **Observed state shown:** --precision {precision}: {bits} significant bits per value; f32 keeps {single}
- **Fix:** run ster generate --cert-policy at --precision f32
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/cert/clamp.sh::a_clamp_at_a_narrower_precision_is_refused`

<a id="ster-cert-clamp-cert-clamp-quantized"></a>

### `ster.cert.clamp.cert-clamp-quantized`

- **What failed:** clamping the hidden states of a generation at --precision {precision}
- **Cause:** --precision {precision} computes every state with the projections' weights quantized, and a receipt names the checkpoint's own weights, so the states it certifies are not the ones the named weights compute
- **Observed state shown:** --precision {precision}: projection weights held quantized
- **Fix:** run ster generate --cert-policy at --precision f32
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/cert/clamp.sh::a_clamp_on_quantized_weights_is_refused`

<a id="ster-cert-clamp-cert-state-not-finite"></a>

### `ster.cert.clamp.cert-state-not-finite`

- **What failed:** reading the hidden state at layer {layer}
- **Cause:** value {position} of the state is not a finite number, so no projection of it is a number
- **Observed state shown:** value {position} of {width}: {value}
- **Fix:** read the states again at --precision f32; a state that overflowed cannot be certified
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/cert/clamp.sh::states_that_are_not_finite_are_refused`

<a id="ster-cert-clamp-cert-kernel-incomplete"></a>

### `ster.cert.clamp.cert-kernel-incomplete`

- **What failed:** taking the prawda proof of concept_projection_clamp_v1
- **Cause:** {why}
- **Observed state shown:** --spec-sha256 {spec}; --certificate-sha256 {certificate}; --proof-class {class}
- **Fix:** pass --spec-sha256 and --certificate-sha256 as `prawda attest SPEC --certificate CERTIFICATE --json` prints them, with the --proof-class prawda's build report gives the implementation ster runs, or none of the three
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/cert/clamp.sh::half_a_prawda_proof_is_refused`

<a id="ster-cert-clamp-cert-verdict-refused"></a>

### `ster.cert.clamp.cert-verdict-refused`

- **What failed:** certifying {response}
- **Cause:** {count} concept(s) are above their threshold: {concepts}
- **Observed state shown:** verdict: refused; receipt {receipt_sha256} written to {output}
- **Fix:** do not deliver the response: {why}
- **Code:** `refused`, exit 1; retrying unchanged will not help
- **Test:** `tests/cert/verdicts.rs::cert_verdicts_refuses_each_case_it_cannot_do`

<a id="ster-cert-clamp-cert-weights-none"></a>

### `ster.cert.clamp.cert-weights-none`

- **What failed:** hashing the model weights in {path}
- **Cause:** the directory holds no .safetensors file, so no weights of the model are there to name it by
- **Observed state shown:** {path}: a directory of {count} entries, none ending in .safetensors
- **Fix:** name the model's weights file, or the directory its .safetensors shards are in, with --weights
- **Code:** `config`, exit 1; retrying unchanged will not help
- **Test:** `tests/cert/receipt.rs::cert_receipt_refuses_each_case_it_cannot_do`

<a id="ster-cert-clamp-cert-sign-key-blank"></a>

### `ster.cert.clamp.cert-sign-key-blank`

- **What failed:** choosing the signing key for the receipt
- **Cause:** --sign-key is blank, so no key in Skarbiec is named to sign with
- **Observed state shown:** --sign-key "{given}"
- **Fix:** name a signing data key kept in Skarbiec (created with `skarbiec datakey new <id> --purpose sign`) with --sign-key, or omit --sign-key to write an unsigned receipt
- **Code:** `config`, exit 2; retrying unchanged will not help
- **Test:** `tests/cert/cli/signing.sh::a_blank_sign_key_is_refused`

<a id="ster-cert-clamp-cert-signing-failed"></a>

### `ster.cert.clamp.cert-signing-failed`

- **What failed:** signing the receipt with key {key_id} through Stado
- **Cause:** {why}
- **Observed state shown:** --sign-key {key_id}
- **Fix:** ensure Stado's `signing` capability admits ster (`stado capabilities resolve signing --consumer ster`) and that key {key_id} exists in Skarbiec (`skarbiec datakey new {key_id} --purpose sign`)
- **Code:** `refused`, exit 1; retrying unchanged will not help
- **Test:** `tests/cert/cli/signing.sh::a_failing_signing_capability_is_refused`
