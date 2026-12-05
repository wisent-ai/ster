# Reward modeling

Part of [Training objectives](README.md). [Policy optimization](policy.md)
scores with the artifact this trainer writes.

`ster tune reward` trains a model that judges text rather than one that writes
it: one scalar per sequence, higher for the response the operator preferred. It
takes the same `--pairs` file as [preference optimization](README.md#preference-optimization),
under the Bradley-Terry objective `-log σ(r_chosen - r_rejected)`.

The head is a single row of `hidden_size` weights applied to the last
position's residual state, which is the only position that has attended to the
whole sequence. It has no bias: a bias is added to both scores and cancels in
the difference, so it would be a parameter with an identically zero gradient.
It is initialized to zeros rather than drawn, because one output row has no
symmetry for a draw to break — which also means a fresh head scores everything
zero and the first loss is exactly `ln 2`, the same identity check `tune dpo`
gives. Only differences are identified by the objective, so the scores in the
report are meaningful against each other and against no external unit.

The head trains together with the adapters beneath it, in one `VarMap` and
under one optimizer, and the run's tensor count is one higher than an adapter
run's because of it. Both are written to one safetensors file: a head reads a
residual stream the adapters shaped, so pairing one with adapters it never saw
would produce scores that mean nothing, and the artifact does not offer that as
a possibility. The sidecar carries a `kind` of `reward` rather than `adapter`,
and the file holds one extra tensor named `reward.head`, shaped
`[1, hidden_size]`. `kind` defaults to `adapter`, so every sidecar written
before it existed still loads and still means what it meant; that is why the
schema version does not move. `ster generate --adapter` refuses a reward
artifact with
`adapter artifact is a reward model, not a generation adapter`, because
attaching its adapters and dropping its head would decode a model nobody
trained.

A pair's `prompt` is rendered as in preference optimization, and the head
reads the answer's last token with the prompt in front. A set mixing pairs
with and without one is refused (`this pair set mixes both`), because policy
optimization renders every completion it judges exactly as the head was
trained — the recorded `chat_template` and `pair_prompts` — and a mixed set has
no one rendering.

Pairs may show images (`"images": [...]`); both sides read them before their
prompt. The report's `pair_images` records whether any pair did, and policy
optimization reads it: an artifact trained with images scores each
completion with its prompt's images in front, and one trained without is
refused for prompts that show images (`ster.tune.reward.images-unshown`).

The report records `pairs`, `pair_prompts`, `pair_images`, `trained_pairs`, `skipped_long`,
`epochs`, `steps`, `trainable_tensors`, `trainable_parameters`, `first_loss`,
`final_loss`, `mean_final_epoch_loss`, `accuracy`, `tied_pairs`,
`mean_chosen_score`, `mean_rejected_score`, `mean_score_margin`, `rank`,
`alpha`, `targets`, `layers`, `learning_rate`, `accumulation`, `batch`,
`chat_template`, and `precision`, with `accuracy`, `tied_pairs` and the scores
measured over the final epoch.

Read `accuracy`, `tied_pairs` and `mean_score_margin` together. Exact ties do
not count as strict wins; a report that ties every trained pair is not evidence
that the head ranked them backwards. Ties alone also do not prove the weights
never moved. Accuracy is a measured share, not a universal pass threshold or
a reason to manufacture an absent tie count as zero. Ster Desktop keeps an
unreported tie count explicit and reports all-tied data without a success grade.
