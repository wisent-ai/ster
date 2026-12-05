# Unreleased: steering workflows, tokenizer declarations, the star request and telemetry

Part of the [changelog](../../../CHANGELOG.md).

- `ster cert emit --sign-key <KEY_ID>` and `ster generate --cert-policy ... --sign-key <KEY_ID>`
  now sign `receipt_sha256` with Ed25519 through Stado's `signing` capability
  (`skarbiec datakey sign`), self-verifying the signature via `skarbiec_crypto::ed25519::verify_strict`
  before writing `signature.key_id` and `signature.signature_b64`. `ster cert verify` now accepts
  `--public-key <BASE64>` (offline strict RFC 8032 verification) and `--verify-signature`
  (online verification through Stado's `signing` capability), and validates that any present
  signature is 64-byte standard base64 (`src/cert/sign.rs`, `tests/cert/cli.sh`). Not built or run here.

- `tests/steering/vectors/methods.sh` trains every direction estimator
  `vector train --method` takes on the four-layer fixture, reading the
  members from the program's own refusal of an unknown method, so a method
  added later is trained without being listed (prevention of defect class
  6afc3749, record A3151C3C). Not built or run here.

- `tests/docs/named-commands.sh` refuses a document whose code block names a
  `ster` command ster does not have, naming the file, line and the exit
  status of `ster <words> --help`; `tests/docs/commands.sh` runs it over
  README.md and docs/ and provokes one refusal (prevention of defect class
  9b1dc108, record B92B7811). Not built or run here.

- `ster.star.journey-storage` no longer gives every storage failure of the
  star request the directory-permission remedy. wisent-onboarding-client
  0.2.0 answers a typed `StorageError` (no state directory, no USER, a file
  it cannot read, write, lock or set aside, a poisoned lock and more), whose
  sentence names its reason and its fix; the cause now quotes it and defers
  to it, and `tests/onboarding/star.sh` asserts that. Not built or run here.

- Every steering workflow declares how it fails
  (`docs/guide/errors/workflow.md`): choosing `--layers`
  (`ster.vector.layers`: a bound or layer that is not a number, a range of
  no layer, a selection of no layer and every layer past the model, named
  together; now usage refusals, exit 2, which used to exit 1), reading a
  prompt set (`ster.prompts`), fitting and scoring a direction
  (`ster.vector.direction`: an unknown `--method`, reads that are not finite,
  naming the side, pair and value, and two sides that read alike), the
  holdout of `optimize` and `curve` (`ster.vector.holdout`, `ster.vector.curve`),
  `vector compare`, `vector project`, `vector score`, `extract` and `parity`
  (one cause per record field, tensor and shape it refuses).
- The pair set, the prompt set, the holdout and `--sizes` are read and
  checked before any weight is mapped, so a wrong one costs no checkpoint
  load; `vector compare` refuses one artifact or more groups than artifacts
  before reading any; `vector score` refuses an empty or missing text before
  the artifact. `vector evaluate` checks the artifact against the model the
  way every steered command does.
- `ster extract` refuses a state that is not finite instead of writing it as
  `null`; `vector compare` with `"layers": []` compares every shared layer
  instead of none.
- `ster model tokenizer create` and the tokenizers a fixture composes declare
  how they fail (`docs/guide/errors/tokenizer.md`): each refusal names the
  path, the token and its position; a repeated token names both positions; a
  post-processor emitting an id the vocabulary lacks names the token; a run
  that fails removes its output and says so, or says what is left and the
  `rm` that removes it.
- `ster converse` (`ster.converse`), `ster star` and `ster request star/*`
  (`ster.star`, one cause per kind the onboarding runtime answers, naming the
  state file, XDG_STATE_HOME, HOME and USER) are catalogued;
  `tests/errors/uncatalogued.json` is empty.
- `ster telemetry` and `ster request telemetry/*` keep the cause
  wisent-errors' telemetry declared (its id, exit status and fix) and say
  which command it was; a detached flush that cannot start is said on
  standard error.
- `ster telemetry show` and `ster request telemetry/show` answer
  `{"events": [...]}` where they answered a bare list, which the request
  protocol refuses as a result (Ster Desktop's **Show what waits** was
  refused `event-shapeless`); `tests/telemetry/telemetry.sh` reads both,
  and it and `tests/support/support.sh` now run the binary under the run's
  own home.
- A refusal raised under another step keeps its declared cause and gains
  that step (`it was pair 3`, `the output this run created was removed`)
  instead of a free-text context line.
- Many refusals whose observed state was fixed text now carry the values of
  their site: the renderings a chat template disagreed on, the CSV line a
  quote opened on, the trait a synthesis writes, the scorer a bearer is for,
  whether HOME is unset or empty, and the like.
- Real tests: `tests/steering/{layers,direction,holdout,workflow,parity}.sh`,
  `tests/models/declaration.sh`, `tests/onboarding/star.sh`, the named
  refusals of `tests/steering/score.sh`, and `tests/tuning/runs/objectives.sh`'s
  one-turn conversation; `tests/tuning/journeys/provenance.mjs` asserts the declared
  sidecar refusals.
- `ster vector train --method random --seed <S>` writes a control direction:
  one standard-normal vector per layer from a stream seeded by `S`, read
  layer after layer, normalized to unit length as every fitted direction is
  and scored on the pairs like one, in the same artifact schema
  (`method: "random"`, `metadata.seed`). `random` without `--seed` is
  `ster.vector.direction.seed-missing` and `--seed` with a fitted method
  `seed-unused`, both refused before the pairs are read; `vector curve` and
  the request bodies take no seed. `TrainingMethod` moved to
  `src/representation/estimator.rs` with `check_seed`, and
  `train_direction` and `workflow::train` take the seed.
  `tests/steering/vectors/layers.sh` provokes both causes and checks that a
  seed draws its directions again.

- `ster cert emit` and `ster cert verify` write and check the
  `wisent.inference-receipt.v1` receipt of one response
  ([docs/guide/cert.md](../../guide/cert.md)): the weights, prompt and
  response by SHA-256 (a weights directory by its sorted `*.safetensors`
  shards), each policy concept's projection of the prompt's hidden state
  (from `--activations`, the file `ster extract` writes, or `--from-model`)
  as prawda's `concept_projection_clamp_v1` folds it in f64, against its
  threshold, the verdict (`pass`, or `refused`, which exits 1 after the
  receipt is written), prawda's digests and proof class (`assumed` unless
  given), and `receipt_sha256` over the canonical JSON compliance-cli
  computes too. Emit measures and never clamps: it reads states after the
  response was generated, so `steered_pass` is left to a generation that
  clamps as it decodes (`ster generate --cert-policy`, below). The
  signature is left empty: no Stado capability
  signs through Skarbiec. Verify names every fault and accepts
  `steered_pass`. `sha2` is now a direct dependency (it was in
  Cargo.lock already). Every cause is declared in `src/failures/cert/mod.rs`
  ([errors/cert.md](../../guide/errors/cert.md)); the catalogue names a
  unit test with the golden receipt compliance-cli checks against, which
  the tree does not hold yet. Not built or run here.
  `tests/cert/cli.sh` runs both verbs through the built binary on the
  four-layer fixture, with a `calm` direction `ster vector train` trains and
  the prompt's states `ster extract` reads:
  - a policy holding calm above the projection the test works out from those
    two files passes;
  - the receipt names that projection, the SHA-256 of the prompt, the
    response and the weights, recomputed by the test, and no text of either
    file;
  - verify finds the receipt valid, unsigned and hashing to what it claims,
    and names a receipt whose verdict was changed after hashing;
  - a policy holding calm below the projection is refused (exit 1), and the
    receipt is still written with the verdict `refused`.

- `ster generate --cert-policy <POLICY> --cert-output <RECEIPT>` clamps as
  the model decodes and writes the receipt of it
  ([docs/guide/cert.md](../../guide/cert.md)). `ster::model::ClampSession`
  runs beside the additive `SteeringPlan` (untouched, so BiPO's gradient
  through `SteeringPlan::from_tensors` is too): at each policy layer, on
  every forward pass (every prompt position on the first, the sampled
  token's position on each after it), after any steering vector there,
  every state is widened to f64 once, clamped by
  `ster::cert::clamp_in_place` (the binary64 left fold `clamp` now calls),
  rounded back to f32 and written into the residual stream and every
  hyper-connection stream. `ClampTrace` keeps each concept's worst raw and
  clamped projection across the generation, `steered` when any clamp ran
  and `within_bound` only while every state stayed within, so the verdict
  is `pass`, `steered_pass`, or `refused` (exit 1, receipt written, no
  response printed) when a later concept's clamp at one layer pushed
  another back above its threshold. The weights default to the files the
  run mapped (`ster::cert::shards_sha256`; `Runtime::weight_files`). It
  takes one `--prompt`, no `--system`, `--adapter` or `--prompts`, and runs
  at `--precision f32` only (`cert-clamp-precision`, declared in the new
  `ster.cert.clamp`, which `ster.generate` uses). `cert-verdict-refused`
  now says which command refused and why. T5's decoder takes the clamp
  too. Not built or run here.

- Steering composes further on `ster generate`, `ster decide`,
  `ster decisions benchmark` and their requests: `--strength` takes
  `layer:strength` pairs as well as one number; `--ablate` and
  `--ablate-everywhere` write directions out of the residual stream (made
  orthogonal first) before any vector is added; `--steer-positions`
  steers only the prompt's pass or only the sampled tokens; and
  `--condition`, `--condition-layer`, `--condition-threshold` and
  `--condition-below` steer an answer only when the prompt's mean state
  points along a direction past a threshold, the reading reported per
  prompt. New causes `strength-unreadable`, `strength-layer-absent`,
  `ablate-layers-many`, `condition-layer-absent`, `condition-threshold`
  and `scope-unknown` on `ster.runtime.steer`; `tests/runtime/steer.sh`
  and `tests/decide/steering.sh`. Not built or run here.

- Reading and fitting directions: `--position last|mean|answer-mean` on
  `vector train`, `curve` and `extract` (recorded in the artifact and read
  back by `evaluate`), `vector optimize --positions`, the `median` and
  `lda` estimators, and every estimator setting as a flag
  (`--pca-iterations`, `--logistic-steps`, `--logistic-learning-rate`,
  `--logistic-l2`, `--lda-shrinkage`) whose value is written to the
  artifact. `vector optimize --strengths` measures the chosen artifact's
  strengths on the held-out pairs, and `--neutral`/`--neutral-tokens`
  report each strength's KL divergence and likelihood change on neutral
  text. `tests/steering/vectors/positions.sh`, `settings.sh`,
  `tests/steering/side-effects.sh`. Not built or run here.

- `ster vector iti` fits an inference-time intervention from the attention
  heads that best separate the pairs on a holdout
  ([ITI](../../guide/steering/methods/iti.md), `ster.vector.iti`,
  `tests/steering/iti.sh`), and `ster vector sae feature` and `sae rank`
  take directions from sparse-autoencoder features in SAELens' or Gemma
  Scope's layout, local or from the Hub
  ([SAE features](../../guide/steering/methods/sae.md), `ster.vector.sae`,
  `tests/steering/sae.sh`). Not built or run here.

- `ster vector export --format gguf` writes a steering artifact as a
  llama.cpp control vector and `ster vector import --format gguf` reads one
  back, layer l being llama.cpp's `direction.{l+1}` (`ster.vector.interop`,
  `tests/steering/interop.sh`). `ster vector sweep` answers a prompt set at
  every strength (and at each `--layers` layer alone), scoring each answer
  along a `--probe` artifact and by the unsteered model's per-token
  likelihood (`ster.vector.sweep`, `tests/steering/sweep.sh`); `ster vector
  combine` writes the normalized weighted sum of artifacts with
  `--orthogonal-to` directions projected out (`ster.vector.combine`,
  `tests/steering/combine.sh`). `ster generate --monitor --monitor-layer`
  scores every answer token along an artifact's direction, as do the
  generate request's and the server's `monitor`
  (`tests/runtime/monitor.sh`). The sources table lists SAELens
  autoencoders, PEFT adapters and llama.cpp control vectors as discovered
  adapters. The `vector/iti`, `vector/sae-feature` and `vector/sae-rank`
  requests run the commands (`tests/steering/requests/features.sh`). Not
  built or run here.

- `ster vector sae-feature` and `ster vector sae-rank` are `ster vector sae
  feature` and `ster vector sae rank`: a command is named noun then verb,
  one word each (the CLI contract), and no hyphenated spelling is kept. The
  `vector/sae-feature` and `vector/sae-rank` requests keep their names. Not
  built or run here.
