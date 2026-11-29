# Inference-time intervention

Part of [steering](../README.md).

`ster vector iti` fits an inference-time intervention (Li et al., arXiv
2306.03341) and writes it as a steering artifact `ster generate --vector`
adds like any other:

```bash
ster vector iti --model <MODEL> --pairs <PAIRS> --output iti.json \
  --layers all --heads 8 --holdout 0.25
```

Every attention head of every layer `--layers` selects is read on both
sides of every pair: the head's output before the attention output
projection mixes the heads, at the last token. A logistic probe is fitted
per head on the pairs before the `--holdout` fraction and scored on the
held-out rest, and the `--heads` heads with the best held-out accuracy (then
margin) are kept. Each kept head's mass-mean shift — the difference of its
two sides' mean outputs over every pair, scaled by the standard deviation of
every output's projection on that difference, as the paper scales it — is
mapped into the residual stream through the columns of its layer's output
projection that head writes, and the shifts are summed per layer.

The artifact carries one vector at each layer a kept head is at and none
elsewhere, `method: "iti"`. Each vector is unit-length like every artifact's;
the length each layer's summed shift had before is kept in
`metadata.shift_lengths` (`layer:length,…`), so the paper's relative
strengths between layers can be restored with a per-layer `--strength`
(`8:4.1,9:2.7`). `metadata.heads` names the kept heads as `layer.head` and
`metadata.selection` says how they were chosen. The printed summary adds
`intervention: {holdout, heads}`, every probed head with its held-out
accuracy and margin and whether it was kept.

`--heads 0` is refused before anything is read, more heads than the
selected layers hold once the model is mapped, and a selected layer that
mixes its positions without attention heads (a state-space, convolution or
recurrent mixer) when it is read. The holdout is checked as
`vector optimize` checks it. Every refusal is on
[errors/workflow.md](../../errors/workflow.md#ster-vector-iti).
