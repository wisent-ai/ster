# Sparse-autoencoder features

Part of [steering](../README.md).

A sparse autoencoder trained on a model's residual stream decomposes a
state into features, and each feature's decoder row is the direction the
autoencoder writes back when that feature fires. `ster vector sae feature`
writes one such direction as a steering artifact, and `ster vector
sae rank` finds the features worth writing.

```bash
ster vector sae rank --model google/gemma-2-2b --sae google/gemma-scope-2b-pt-res \
  --sae-path layer_12/width_16k/average_l0_82 --pairs pairs.json --layer 12 --top 10
ster vector sae feature --model google/gemma-2-2b --sae google/gemma-scope-2b-pt-res \
  --sae-path layer_12/width_16k/average_l0_82 --layer 12 --feature 4242 --output feature.json
```

`--sae` names a local directory or a Hugging Face repository (at
`--sae-revision`, its default branch when omitted), and `--sae-path` the
folder inside it that holds one autoencoder, for a release of many. Two
layouts are read: SAELens' `cfg.json` beside `sae_weights.safetensors`,
looked for first, and Gemma Scope's `params.npz`. Both hold `W_enc
[d_in, d_sae]`, `b_enc [d_sae]`, `W_dec [d_sae, d_in]` and `b_dec [d_in]`,
and a JumpReLU autoencoder a `threshold [d_sae]` too. A state is encoded as
ReLU of `(x - b_dec) W_enc + b_enc`, without the subtraction when SAELens'
`apply_b_dec_to_input` is false and always without it for Gemma Scope, and
with a threshold every pre-activation at or below its feature's threshold
is zero instead.

`--layer` is the model layer whose residual stream the autoencoder reads,
and it is required: a release names its hook in its own convention
(`blocks.12.hook_resid_post`), which the artifact records as
`metadata.sae_hook` but Ster does not translate.

`sae feature` writes feature `--feature`'s decoder row, made unit-length,
as the one vector of an artifact at `--layer`, `method: "sae-feature"`,
`trait_name: "sae feature <F>"`, with `metadata.sae`, `sae_layout`,
`feature` and `decoder_length` (the row's length before it was made
unit). `sae rank` reads both sides of every pair at `--layer` at the last
token, as `vector train` reads them by default, encodes each, and prints
the `--top` features by `difference`, the mean activation on the positive
sides minus the mean on the negative sides, each with `mean_positive`,
`mean_negative` and `pairs_higher` (how many pairs activate it more on
their positive side); equal differences are listed in feature order.

`--top 0` is refused before anything is read; a directory or repository
holding neither layout, weights whose shapes disagree and a feature past
the last before the model is mapped; an autoencoder of another width than
the model's stream once it is. Every refusal is on
[errors/workflow.md](../../errors/workflow.md#ster-vector-sae).
