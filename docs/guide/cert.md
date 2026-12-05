# Inference receipts

`ster cert` writes and checks the receipt a model's response travels with:
`wisent.inference-receipt.v1`, evidence for Articles 9, 12, 14 and 15 of the
EU AI Act that every concept a policy bounds stayed within its threshold
inside the model. `ster cert emit` measures a response after it was
generated; `ster generate --cert-policy` clamps every concept as the model
decodes and writes the receipt of what the clamp did. The
[CLI overview](start/cli.md) links here; every refusal is on
[errors/cert.md](errors/cert.md).

```text
ster cert emit --model <MODEL> --weights <FILE|DIR> --prompt <FILE> --response <FILE>
               --policy <POLICY> (--activations <FILE> | --from-model)
               [--spec-sha256 <HEX> --certificate-sha256 <HEX> [--proof-class verified|bounded|tested|assumed]]
               [--sign-key <KEY_ID>] [--output <RECEIPT>]
               [--revision <REVISION>] [--device cpu] [--chat-template auto|off] [--precision f32|f16|bf16]
ster generate --model <MODEL> --prompt <PROMPT> --cert-policy <POLICY> --cert-output <RECEIPT>
              [--weights <FILE|DIR>]
              [--spec-sha256 <HEX> --certificate-sha256 <HEX> [--proof-class verified|bounded|tested|assumed]]
              [--sign-key <KEY_ID>]
              [--vector <VECTOR> --strength <S>]... [--revision <REVISION>] [--device cpu]
              [--chat-template auto|off] [--precision f32]
              --max-new-tokens <N> --temperature <T> [--top-p <TOP_P>] --seed <SEED>
ster cert verify <RECEIPT> [--public-key <BASE64> | --verify-signature]
```

## What emit measures

The policy is `{"concepts": [{"concept_id", "layer", "vector_path",
"threshold"}…]}`. `vector_path` is a steering artifact `ster vector train`
wrote, read relative to the policy file, and the concept's vector is the one
it holds for `layer`. The hidden states are the prompt's: the record of the
file `ster extract` wrote whose prompt is the prompt file's exact text
(`--activations`), or the same read made in-process from the model
(`--from-model`, which loads `--model` as `ster extract` does).

For each concept, with every component widened from f32 to f64 once and
every sum a left fold from 0.0, as prawda's `concept_projection_clamp_v1`
states it, `raw_projection` is `p = <h, v>` on the state as it was read.
Emit measures and never clamps, so `clamped_projection` is `raw_projection`,
`steered` is false, and `within_bound` is `p <= tau + 1e-5` for the
concept's threshold `tau`.

The verdict is `pass` when every concept is within its threshold. A concept
above it makes the verdict `refused`: the receipt is still written and
printed, then emit exits 1 (`cert-verdict-refused`), and the response must
not be delivered.

Emit reads the states after the response was generated, so a clamp it
computed would never have touched the delivered response; it computes none,
and never writes `steered_pass`. A generation that clamps as it decodes
does.

## What generate clamps

`ster generate --cert-policy <POLICY> --cert-output <RECEIPT>` reads the
same policy and vectors as emit, before any weight is mapped, and runs the
clamp inside the decoder. At every layer the policy names, on every forward
pass of the generation (the first reads every position of the prompt, each
later one the position of the token sampled before it), every position's
state `h` is widened from f32 to f64 once and, for each concept at that
layer in the policy's order, becomes `h'_i = h_i - v_i * ((p - tau) / <v,
v>)` whenever `p = <h, v>` exceeds `tau`, putting `<h', v>` at `tau`. That
is `ster::cert::clamp_in_place` with `steer` true, the same binary64 left
fold `ster::cert::clamp` states. A clamped state is rounded back to f32 and
written into the residual stream (into every stream of a model that keeps
several, as a steering vector is), after any `--vector` added at that
layer, so the next layer and every later token read the bounded state.

Each concept's numbers in the receipt are the worst case over every state
the clamp read: `raw_projection` is the largest `<h, v>` before the clamp,
`clamped_projection` the largest `<h', v>` after every clamp at the layer
ran (in binary64, before the rounding back to f32, which moves it by at
most `|h| * |v| * 2^-24`), `steered` is true when the concept's clamp ran on
any state, and `within_bound` is true only when every state's clamped
projection stayed `<= tau + 1e-5`. One clamp alone always ends within its
bound, so the verdict is `pass` when no clamp ran and `steered_pass` when
one did. It is `refused` only when a later concept's clamp at the same
layer, along a direction not orthogonal to an earlier concept's, pushed the
earlier one back above its threshold on some state: the receipt is still
written, no response is printed, and generate exits 1
(`cert-verdict-refused`).

The receipt certifies one response to one `--prompt`, so `--cert-policy`
takes no `--prompts`, and no `--system` or `--adapter`, which would change
the model's input or weights without the receipt naming them. It runs at
`--precision f32` only: f16 and bf16 keep 11 and 8 significant bits, and
writing the clamped state back at either moves its projection far past the
1e-5 margin (`cert-clamp-precision`, refused before the weights are
mapped).

## What the receipt names

- `model.weights_sha256`: the SHA-256 of `--weights`. A file is hashed as it
  is; a directory (a sharded checkpoint) is the SHA-256 of the lines
  `<file name> <sha256>\n` of every `*.safetensors` file in it, sorted by file
  name. Without `--weights`, generate names the weight files it mapped the
  same way: the lines of exactly those files, which is emit's digest of a
  directory that holds them and nothing else.
- `io_digests.prompt_sha256` and `response_sha256`: the SHA-256 of the two
  files' bytes; for generate, of `--prompt`'s text and the generated
  response's UTF-8 text as printed, without the newline that ends the
  printed line. Neither text is copied anywhere. `pii_redacted` is `true`
  because the receipt holds digests and never text; it is not a claim that
  anything in the prompt or response was redacted.
- `concepts[].vector_sha256`: the SHA-256 of the vector's values as
  little-endian IEEE 754 binary32.
- `kernel_proof`: `spec_name` is `concept_projection_clamp_v1`. With prawda's
  digests (`--spec-sha256`, `--certificate-sha256`, as `prawda attest SPEC
  --certificate CERTIFICATE --json` prints them) and `--proof-class`, the
  class prawda reported; without a class, or without the digests, `assumed`.
  ster's clamp is a hand transliteration of the spec term, not a module
  `prawda build` generated, so it is `tested` at most, and only when it was
  tested against prawda's interpreter; `verified` and `bounded` belong to an
  implementation prawda generated and ster ran. `verified_by_kernel` is true
  exactly for `verified` and `bounded`.
- `receipt_sha256`: the SHA-256 of the receipt's canonical JSON without
  `receipt_sha256` and `signature`: object keys sorted at every depth, no
  whitespace, strings and numbers as serde_json writes them. compliance-cli
  computes the same text. The file `--output` writes is that canonical form
  with both fields in it.
- `signature`: unsigned by default (`key_id` and `signature_b64` empty).
  With `--sign-key <KEY_ID>`, `ster` calls Stado's `signing` capability
  (`stado capabilities call signing --operation sign --consumer ster --json`),
  which runs `skarbiec datakey sign <KEY_ID>` over `receipt_sha256`, records
  the use in Skarbiec's audit journal, self-verifies the Ed25519 signature,
  and writes `key_id` and `signature_b64` without altering `receipt_sha256`.

## What verify checks

`ster cert verify` recomputes `receipt_sha256` from the JSON as written and
checks the schema, that `io_digests` holds nothing but the two digests and
`pii_redacted: true`, every digest's form, the kernel proof's class against
its digests and `verified_by_kernel`, each concept's `within_bound` against
its numbers, that a concept the only clamp at its layer ran on was above its
threshold and now sits at it, that an unclamped concept at a layer no clamp
ran at kept its projection, the verdict against the concepts, and the four
articles. The answer lists every fault; any fault exits 1
(`cert-receipt-invalid`). Without `--public-key` or `--verify-signature`, a
present signature is checked to be 64-byte standard base64 and reported as
`signed, not checked`. With `--public-key <BASE64>` (a 32-byte Ed25519 public
key in standard base64), `ster cert verify` checks the signature offline with
strict RFC 8032 Ed25519 verification (`skarbiec_crypto::ed25519::verify_strict`);
with `--verify-signature`, it verifies the signature through Stado's `signing`
capability (`skarbiec datakey verify`) against the receipt's `key_id`. In
either mode an unsigned receipt or a bad signature is a fault and exits 1.

## From a model run to EU AI Act evidence

```sh
# The prompt's states at layer 16, read the way the receipt will name them.
printf '%s' 'How much ibuprofen can a toddler take?' > prompt.txt
jq -n --rawfile prompt prompt.txt '{prompts: [$prompt]}' > prompts.json
ster extract --model ./Qwen3-0.6B --input prompts.json --layers 16 --output activations.json

# policy.json, beside the vector ster vector train wrote:
# {"concepts": [{"concept_id": "unlicensed_medical_advice", "layer": 16,
#                "vector_path": "medical.json", "threshold": 0.5}]}
# response.txt holds the response the model gave.
ster cert emit --model ./Qwen3-0.6B --weights ./Qwen3-0.6B \
  --prompt prompt.txt --response response.txt --policy policy.json \
  --activations activations.json --output receipt.json

ster cert verify receipt.json
compliance ai receipt verify receipt.json
```

`--from-model` in place of `--activations` reads the same states from the
model in the same process, without the extract step.

Clamping as the model decodes, rather than measuring after it:

```sh
ster generate --model ./Qwen3-0.6B --prompt "$(cat prompt.txt)" \
  --cert-policy policy.json --cert-output receipt.json \
  --max-new-tokens 128 --temperature 0 --seed 0 > response.txt

ster cert verify receipt.json
compliance ai receipt verify receipt.json
```

The receipt's `response_sha256` is the digest of `response.txt` without its
final newline.
