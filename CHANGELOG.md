# Changelog

## Unreleased

- Every Hugging Face Hub request a model or SAE load makes stands in the load's own wait line
  (`czekam: <file> of <model>`), and a rank's connection to another rank's shard service is
  announced on stderr with the `--rank-timeout` bound it ends at (`granica:`), instead of
  connecting silently.

- The onboarding-events route a sources report goes to is read from Stado's answer by the shared
  `stado-family` crate; a report not sent says the command, what Stado said and what settles it.

- `ster tune --checkpoint-after <MILLISECONDS>` checkpoints by working time into the run it
  continues or a new `~/.ster/runs/<id>/` after the first step that ends that much work past
  the last checkpoint. No interval is assumed: a run given neither `--checkpoint` nor
  `--checkpoint-after` keeps no checkpoint (the 30-minute default, a value nobody stated, and
  `--no-checkpoint`, which only turned it off, are gone). Every checkpoint `latest` names is sent to Stado's
  object store as `stado://ster/runs/<id>/`, and `--resume` of a directory this host does not
  hold fetches it from there first (`ster.tune.resume.checkpoint-unfetched` when Stado cannot
  answer). A whole checkpoint resumes on any world size and split; only one written with
  `--sharded-checkpoint` is bound to the mesh it was written on.

- A Hub download that breaks off (the connection, a full disk) no longer leaves its
  `blobs/<etag>.incomplete` file in the Hugging Face cache: it is removed before the failure is
  answered, and a removal that fails is named beside the fetch's own failure
  (`src/runtime/hub/keeping.rs`). The cache itself stays the operator's to clear, since every
  `huggingface_hub` client on the host shares it.

- `ster tune grpo --environment` asks the environment about every open conversation's turn at
  once, as many at a time as a forward pass samples, instead of one conversation after another,
  so a served environment's workers answer a turn's conversations together. The answers are read
  in order, so the refusal is still the earliest conversation's.

- Models are loaded, run, trained and quantized with wisent-tensor, wisent-nn and
  wisent-transformers (named `candle_core`, `candle_nn` and `candle_transformers`), and tokenizers
  read, built and declared with wisent-tokenizers (named `tokenizers`). They compute on the CPU:
  `--device metal` and `--device cuda` are refused as devices this build lacks, the NCCL
  all-reduce is unavailable, and safetensors files are read into memory rather than mapped.
  GGUF weights of every ggml kind up to Q8_K and BF16 are dequantized as before; Q8_0, Q4_0 and
  f32 blocks are written for control vectors and quantized bases. Sampling draws from a
  generator of its own seeded as before, so a seed gives other continuations than Candle's.

- A Hub checkpoint is listed and fetched by Ster's own Hugging Face Hub client instead of the
  `hf-hub` crate, into the cache `huggingface_hub` keeps (`HF_HUB_CACHE`, else `HF_HOME/hub`,
  else `~/.cache/huggingface/hub`; blobs, snapshot links and refs as it writes them), with
  `HF_TOKEN` or the stored login token and `HF_ENDPOINT`. No progress bar is drawn; the wait
  line names each file. `ster.model.checkpoint.hub-client` is gone: starting the client cannot
  fail.

- The binary16 and bfloat16 widths (11 and 8 significant bits) and binary16's largest finite
  value (65504) are written out instead of read from the `half` crate.

- Vision images are decoded by `wisent-media` instead of the `image` crate (PNG, JPEG, GIF,
  WebP, TIFF, BMP; alpha dropped and grey copied to RGB as before). An image whose samples are
  deeper than 8 bits is still refused, now naming its depth.

- `wisent-errors` is required by version `2.6` (`version = "2.6"` in Cargo.toml) instead of `1.0.0`, which its `2.6.x` tags do not meet.

- stado-wait (`0.2.4`), stado-notice (`0.1.0`) and wisent-formats (`0.2.0`) are required by
  version, not by repository alone.

- `ster sources share` reports through the Stado that `stado_program::program()` finds
  (stado-program 0.1.0, by version): STADO_BIN, else `stado` on PATH, else the installed one.
  Before, it ran a bare `stado` from PATH when STADO_BIN was unset.

Every change since the last release, by area:

- [Desktop requests, the failure catalogue and the real tests](docs/changelog/unreleased/requests.md)
- [Loading models, configs, tokenizers and fixtures](docs/changelog/unreleased/library/models.md)
- [Chat templates, encoding, devices, generation and steering](docs/changelog/unreleased/library/runtime.md)
- [Typed decisions and calibration](docs/changelog/unreleased/decisions.md)
- [Tuning](docs/changelog/unreleased/library/tuning.md)
- [Pair sets, the workspace and synthesis](docs/changelog/unreleased/pairs.md)
- [Steering workflows, tokenizer declarations, the star request and telemetry](docs/changelog/unreleased/steering.md)
- [The product's names, read from wisent-names.json](docs/changelog/unreleased/names.md)

A release is staged before it is promoted: its `staging` delivery (`stado
release stage`) installs the darwin-arm64 archive into an account of its own
(`release/staging-install.sh`) and `bin/ster --version` must name the
released version there (`release/staging-journey.sh`); a release that does
not pass is never promoted.
