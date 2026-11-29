# Quantized checkpoints

Part of the models guide; the [README](../../../README.md) links here.

A checkpoint whose `config.json` states a `quantization_config` of
`quant_method` `gptq`, `awq` or `mxfp4` loads as the checkpoint it was
quantized from: every weight the decoder asks for is read from the packed
tensors, unpacked and scaled back into a dense tensor in the run's
`--precision`, under the name the decoder asks for. Every command that maps
weights — generation, serving, every `ster vector` and `ster tune` verb —
reads it as it reads a dense checkpoint, and steering artifacts, adapters
and merges made on it fit the dense checkpoint too. The memory is the dense
checkpoint's, not the quantization's: dequantizing on load is what keeps
every family's forward pass, steering and training exact, and a GGUF file
remains the way to run in quantized memory.

| `quant_method` | Read | A weight is |
| --- | --- | --- |
| `gptq` (AutoGPTQ, Transformers' `GPTQConfig`) | `bits` 4 or 8; `qweight`, `qzeros`, `scales`, `g_idx` (its absence meaning input / `group_size`) | `scale · (q − (zero + 1))`; `scale · (q − zero)` when `checkpoint_format` is `gptq_v2` |
| `awq` (AutoAWQ, `version` `gemm`) | `bits` 4; `qweight`, `qzeros` in AWQ's nibble order, `scales` | `scale · (q − zero)` |
| `mxfp4` (GPT-OSS) | `{name}_blocks` of E2M1 pairs and `{name}_scales` of E8M0 exponents | the E2M1 value times `2^(scale − 127)`; a stack of experts has its last two axes swapped as Transformers lays them |

A tensor stored dense — norms, embeddings, the head, biases — is read as it
is. Dequantization applies to checkpoints in Transformers' layout
(`config.json` beside safetensors), where every quantizer above writes.

Another quantization (`bitsandbytes`, `hqq`, `fp8`, …) is refused naming
what is dequantized (`ster.model.config.quantized`); a supported method at a
setting it is not read at — GPTQ at 3 bits, AWQ's GEMV layout — with the
setting and what is read (`ster.model.config.quantized-setting`); and a
packed tensor whose shape is not the one its quantizer writes for that
weight with the tensor, its shape and the expected one
(`ster.model.config.quantized-tensor`). Every refusal is on
[errors/model-config.md](../errors/model-config.md).
