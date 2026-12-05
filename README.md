<!-- wisent-banner:start -->
<p align="center">
  <img src="assets/readme-banner.webp" alt="ster by Wisent" width="100%">
</p>
<!-- wisent-banner:end -->

<!-- wisent-readme-signals:start -->
[![Source](https://img.shields.io/badge/GitHub-Source-181717?logo=github)](https://github.com/wisent-ai/ster) [![Issues](https://img.shields.io/badge/GitHub-Issues-181717?logo=github)](https://github.com/wisent-ai/ster/issues) [![Wisent](https://img.shields.io/badge/Wisent-Website-0B0B0B)](https://wisent.com) [![Discord](https://img.shields.io/badge/Discord-Join-5865F2?logo=discord&logoColor=white)](https://discord.gg/qRjpkthq54) [![LinkedIn](https://img.shields.io/badge/LinkedIn-Follow-0A66C2?logo=linkedin&logoColor=white)](https://www.linkedin.com/company/wisent-ai/) [![X](https://img.shields.io/badge/X-Follow-000000?logo=x&logoColor=white)](https://x.com/wisentai) [![Enterprise](https://img.shields.io/badge/Enterprise-Book%20a%20call-0B0B0B?logo=calendly)](https://calendly.com/lbartoszcze)
<!-- wisent-readme-signals:end -->

[![Source](https://img.shields.io/badge/GitHub-Source-181717?logo=github)](https://github.com/wisent-ai/ster)
[![License](https://img.shields.io/github/license/wisent-ai/ster)](LICENSE)
[![Discord](https://img.shields.io/badge/Discord-Join-5865F2?logo=discord&logoColor=white)](https://discord.gg/qRjpkthq54)

# Ster

Ster is a native Rust toolkit for representation reading and activation steering
in open-weight language models. It reads hidden states from selected transformer
layers, learns directions from contrastive examples, evaluates whether those
directions separate the requested trait, and applies them during generation. It
also trains the weights themselves: LoRA adapters under a supervised, a
preference, a reward-modelling or a policy-gradient objective, and the tools to
merge, score and inspect what comes out. And it reads decisions: typed
questions about a state answered from one forward pass, with a probability for
every option and no text generated.

The product is **Ster**. Wisent is the company that builds it.

## Current product contract

Ster 0.15 provides one binary and one library crate. Both use the same versioned
JSON artifacts and native Candle runtime.

Included now:

- local and Hugging Face checkpoints published as Safetensors, unquantized or
  GPTQ, AWQ or MXFP4 quantized, of the decoder families listed with what each
  config adds in [supported model families](docs/guide/models/families/decoders.md);
  a family, quantization, activation, rotation or adapter target outside them
  is refused by name before weights are loaded or an adapter is built;
- CPU execution, with compile-time Metal and CUDA backends, any one GPU of a
  host chosen with `--device cuda:N` (plain `cuda` is the first);
- pair-set authoring and inspection for duplicates, length balance and
  diversity, with no model loaded, and seeded splits and samples of a set
  (`ster pairs split --holdout --seed`, `ster pairs sample --count --seed`)
  for protocols run over several seeds;
- synthetic pair generation from a trait description, written either by the
  local runtime or by a hosted model Stado's inference alternatives answer,
  with every answer judged for a refusal by the model that wrote it;
- hidden-state extraction from any selected transformer layer, read at the
  last token, the mean over a side or the mean over its answer
  (`--position`);
- contrastive activation addition (`caa`), principal-direction (`pca`),
  logistic-probe, median-difference (`median`) and shrunk Fisher
  discriminant (`lda`) training, every estimator setting a flag recorded in
  the artifact, and seeded random control directions
  (`--method random --seed`) normalized exactly as the fitted ones;
- holdout selection across reading position, method and layer, published as
  the scored candidate table the choice was made on, with the chosen
  artifact's strengths measured on the held-out pairs;
- artifact evaluation by pair-ordering accuracy and projection margin, and
  per strength by pair ordering and by divergence on neutral text;
- inference-time intervention fitted from the attention heads that best
  separate the pairs, and steering directions from sparse-autoencoder
  features (SAELens and Gemma Scope layouts);
- additive residual-stream steering during autoregressive generation, per
  layer strengths, directions ablated at their layers or everywhere,
  steering of the prompt's pass or of the sampled tokens only, and steering
  gated by a condition read on the prompt;
- an OpenAI-compatible server with per-request steering, log-probabilities,
  embeddings and prefix caching;
- LoRA supervised fine-tuning of local checkpoints from prompt and completion
  examples, with rank-stabilized (`--rank-stabilized`) and weight-decomposed
  (`--dora`) adapters on every trainer;
- direct preference optimization, its IPO variant, and KTO, ORPO and SimPO,
  over a contrastive pair set, scored against the frozen reference the same
  weights already carry where the loss reads one;
- distilling a steered model into adapters (`ster tune distill`), so the
  unsteered model with them answers as the steered one did;
- Bradley-Terry reward models: a scalar head trained with the adapters beneath
  it and written in the same artifact;
- group-relative policy optimization against a reward model or an offline
  deterministic reward, with a KL penalty to the frozen base;
- merging an adapter into the base weights as a standalone checkpoint;
- frozen adapter artifacts applied at generation time;
- deterministic JSON pair, activation, steering, and evaluation formats.
- typed decisions — a choice from named options, a score on ordered levels,
  or a yes/no — read from the next-token distribution over answer letters
  after one cached pass over the state, every option shown under every
  letter so the model's letter preference cancels, in TypeSafe's System One
  request and answer shapes, steered by any number of steering artifacts
  when `--vector`/`--strength` are given;
- temperature calibration of those decisions on labelled examples, reported
  with negative log-likelihood, expected calibration error, accuracy, and a
  shuffled-state control;
- multiple-choice benchmarks of a model, with or without steering, on
  labelled sets fetched from classification or per-row multiple-choice
  datasets (ARC, MMLU, HellaSwag): per-question gold, prediction and option
  probabilities, base and steered accuracy, and the questions steering
  turned right and wrong;

Explicit boundaries:

- The native runtime implements the decoder families above and T5's
  encoder-decoder (`model_type: "t5"`, which `ster generate` reads the
  prompt into and answers from) and no others. A config naming any other
  `model_type` fails before weights are loaded rather than silently running
  a wrong decoder; a T5 checkpoint refuses the whole-sequence passes
  (training, evaluation, serving) by name.
- Ster controls local open-weight models. Hosted model routing belongs to
  Stado's inference alternatives (Brama among them).
- Steering reads hidden states, so it always runs on a local open-weight model.
  Writing pair text needs no activations, so `ster pairs synthesize` may take
  its generator from `stado capabilities call inference --consumer ster`
  instead. Ster holds no provider credential, names no gateway and speaks no
  provider API.
- Fine-tuning trains low-rank adapters, and on a reward run the scalar head
  that reads them, unless `--full` asks it to train every base weight in f32
  (`sft`, `dpo`, `grpo`, `decide`). `--batch-size` folds rows into one padded
  forward pass, and gradient accumulation folds forwards into one step. A run
  is one process, or several processes the operator starts with
  `--world-size`, `--world-rank` and `--rendezvous`, which average their
  gradients over TCP (or NCCL on CUDA). Ster places no work on a fleet, and
  nothing places Ster: every rank trains on a machine you start it on.
- No objective consults a hosted model. `ster tune grpo` takes its reward from
  a reward model you trained or from a deterministic function of the
  completion; there is no judge model and no LLM-as-critic wired into any
  gradient.
- Ster does not place work on a fleet, and manages no credentials: it has no
  credential store, no credential lifecycle, and reads what it needs from the
  environment it was started in. Neither responsibility is delegated to another
  product. The compute registry declares no Ster placement profile, no Ster OS
  unit, and no Ster workload; `stado fleet list` places Ster nowhere; and
  Skarbiec has no record of Ster in its source, README or documentation. If you
  need a run on a bigger machine, you start Ster on that machine yourself.
- Release delivery is the one thing another product does do for Ster: Stado
  installs the built binary from the `.wisent-release.json` this repository
  ships. See [Installing through the release installer](docs/guide/start/install.md#installing-through-the-release-installer).
- The previous Python package and `wisent` command were removed in the Rust
  cutover. Python namespace compatibility is not part of the Ster contract.

## Install

Install the current release through Stado, which places `ster` on `PATH`:

```bash
# run the ster release installer at stado://releases/ster/<version>/<platform>/install.sh
```

From this source checkout, kompilator builds it (no Cargo runs):

```bash
mkdir -p .build/ster
WISENT_OUTPUT_DIR="$PWD/.build/ster" stado product kompilator stage --bin ster
```

Metal and CUDA are build-time choices:

```bash
WISENT_OUTPUT_DIR="$PWD/.build/ster" stado product kompilator stage --bin ster --features metal
WISENT_OUTPUT_DIR="$PWD/.build/ster" stado product kompilator stage --bin ster --features cuda
```

The crates.io name `ster` is currently unclaimed and is not Ster's release
surface. `pip install ster` installs unrelated software from another publisher.

Delivery through Stado and the checkpoint cache: [installing and where downloads land](docs/guide/start/install.md).

## First steering workflow

From a pair set to a steered generation — importing or writing the set,
adding, synthesizing, importing and inspecting pairs, training a direction and
generating with it — is walked through in the
[first steering workflow](docs/guide/start/first-workflow.md).

## CLI

Every command, what the Python `wisent` CLI called it, and the guide of each
command family are listed in the [CLI overview](docs/guide/start/cli.md). Run
`ster <command> --help` for exact arguments; every answer is one JSON document
on stdout, and the global `--text` flag prints it as `path: value` lines.

What Ster reports and only with your consent (`ster telemetry`), how to ask its
support for help (`ster support`) and how to try every functionality on this
machine (`ster doctor`) are in the [CLI overview](docs/guide/start/cli.md#telemetry-support-and-doctor).

## Architecture

How one Candle decoder pass serves inference, steering and training: [architecture](docs/guide/start/architecture.md).

## Documentation and support

- Product documentation: https://ster.wisent.com/docs
- Source and defects: https://github.com/wisent-ai/ster
- Community: https://discord.gg/qRjpkthq54
- Private vulnerabilities: GitHub Security Advisories for this repository

Ster is pre-1.0; artifact schema changes and supported-model expansion follow its versioned release contract.

## Import

Ster's import adapters, each named for the source it reads, are listed by `ster
sources [--all]`: example sets read by `tune sft --examples` (`openai-fine-tuning`,
`sharegpt`, `alpaca`), preference rows read by `pairs import --benchmark
preference` (`hugging-face-preferences`, `dpo`, `preferences-comparisons`),
checkpoints read by `--model` (`transformers-checkpoint`, `gguf`,
`hugging-face-cache`), and the rest named with why (`parquet-or-arrow`,
`repeng`, `steering-vectors`, `transformerlens`, `nnsight`, `sae-lens`,
`mlx-model`, `pytorch-checkpoint`, `peft-lora-adapter`, `mlx-lora-adapter`,
`evaluator-verdicts`). `ster sources discover <adapter> --path <file>` reads
one file at a time; an adapter named by the import plan's requirement number it
was first listed under is refused naming its name
(`ster.sources.sources-adapter-renamed`). `ster doctor --check import-sources`
names what waits
outside. `ster sources share yes | no` answers, once, whether each discovery
reports `ster.sources.discovered` (the adapter, whether the file is that source,
its examples or pairs rounded into buckets, under a random subject; never a
row or path) to Wisent Integrations with `STER_STADO_INTEGRATION_TOKEN`; until
then `ster sources` asks with exactly that event, the answer is kept in
`$XDG_CONFIG_HOME/ster/sources-share.json` (one that cannot be written is
`ster.sources.sources-share-unkept`), and each discovery's `reported` says
whether it was sent.

## License

MIT — see [LICENSE](LICENSE).
