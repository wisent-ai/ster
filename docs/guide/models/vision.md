# Image input: the Wisent vision-language layout

Ster reads images with models Wisent pretrains itself. Zrodlo writes the
checkpoint and Ster loads it, generates with it (`ster generate --image`) and
fine-tunes it (SFT examples with `images`). This page is the contract between
the two. Every field, tensor name, shape and number below is required exactly
as written. Ster refuses anything else by name and does not infer a missing
value.

The layout is a Llama-layout decoder plus three additions:

1. a SigLIP-layout vision transformer under `vision_tower.vision_model.`,
2. a two-layer LLaVA-layout projector under `multi_modal_projector.`, and
3. image-token splicing into the decoder's token embeddings.

It mirrors these Transformers sources:

| Part | Mirrors | Transformers file |
|---|---|---|
| Tower: patch embedding, position table, pre-norm encoder layers, post-norm | `SiglipVisionEmbeddings`, `SiglipAttention`, `SiglipMLP`, `SiglipEncoderLayer`, `SiglipVisionTransformer` | `<transformers>/src/transformers/models/siglip/modeling_siglip.py` |
| Projector | `LlavaMultiModalProjector` (`linear_1`, activation, `linear_2`) | `<transformers>/src/transformers/models/llava/modeling_llava.py` |
| Tensor prefixes | `LlavaForConditionalGeneration` checkpoints with a SigLIP tower (`vision_tower.vision_model.…`, `multi_modal_projector.…`) | `<transformers>/src/transformers/models/llava/modeling_llava.py` |
| Features fed to the projector | PaliGemma's `get_image_features`: the tower's `last_hidden_state`, every patch, no CLS token | `<transformers>/src/transformers/models/paligemma/modeling_paligemma.py` |
| Image tokens before BOS | PaliGemma's `build_string_from_input` | `<transformers>/src/transformers/models/paligemma/processing_paligemma.py` |
| Preprocessing fields | `SiglipImageProcessor` (the slow, PIL-based one) | `<transformers>/src/transformers/models/siglip/image_processing_siglip.py` |
| Resize arithmetic | Pillow's two-pass 8-bit resampler | `<Pillow>/src/libImaging/Resample.c` |

The decoder is unchanged. Its weights stay `model.embed_tokens.weight`,
`model.layers.{i}.…`, `model.norm.weight` and `lm_head.weight`, and a
text-only Llama reader still opens the checkpoint because it ignores the added
keys and tensors.

## Model directory

| File | Contents |
|---|---|
| `config.json` | The Llama config, plus `image_token_id`, `projector_hidden_act` and `vision_config` (below). |
| `model.safetensors` (or shards with `model.safetensors.index.json`) | Decoder, tower and projector tensors, all in one dtype. |
| `tokenizer.json` | The text tokenizer. |
| `preprocessor_config.json` | Image preprocessing (below). Ster refuses to load a checkpoint whose config states `vision_config` without it. |

## `config.json`

The decoder config keeps `"model_type": "llama"` and every field a Llama
config has. It adds three top-level keys:

| Key | Type | Contract |
|---|---|---|
| `image_token_id` | integer | The token id whose positions receive image features. `1 ≤ image_token_id < vocab_size`. It must not be 0, because Ster fills right-padded training rows with id 0. The tokenizer must never produce it from text; Ster refuses a prompt whose text encodes to it. Reserve it as an added special token (for example `<image>`) so tools can name it. |
| `projector_hidden_act` | string | The projector's activation: `"gelu_pytorch_tanh"` (tanh approximation) or `"gelu"` (exact, erf). |
| `vision_config` | object | The tower, with exactly the keys below. |

`vision_config`:

| Key | Type | Contract |
|---|---|---|
| `model_type` | string | `"siglip_vision_model"`. |
| `hidden_size` | integer | Tower width `D_v`. Divisible by `num_attention_heads`. |
| `intermediate_size` | integer | Tower MLP width `F_v`. |
| `num_hidden_layers` | integer | Encoder layers `L_v` ≥ 1. |
| `num_attention_heads` | integer | Heads `A_v`. Head width is `D_v / A_v`. |
| `num_channels` | integer | Pixel channels `C`. Ster decodes images to RGB, so it is `3`. |
| `image_size` | integer | Square input side `S` in pixels. |
| `patch_size` | integer | Square patch side `P`. `S` must be divisible by `P`. |
| `layer_norm_eps` | number | Epsilon of every tower LayerNorm, positive. |
| `hidden_act` | string | The tower MLP activation: `"gelu_pytorch_tanh"` or `"gelu"`. |

Derived values:

- `G = S / P` patches per side.
- `N = G²` patches per image, and also tokens per image.
- `D` is the decoder's `hidden_size`.

Example: `image_size` 224 and `patch_size` 14 give `G = 16` and `N = 256`.

## Tensors

All tensors share one dtype, the same as the decoder's. Biases are required.

| Name | Shape |
|---|---|
| `vision_tower.vision_model.embeddings.patch_embedding.weight` | `[D_v, C, P, P]` |
| `vision_tower.vision_model.embeddings.patch_embedding.bias` | `[D_v]` |
| `vision_tower.vision_model.embeddings.position_embedding.weight` | `[N, D_v]` |
| `vision_tower.vision_model.encoder.layers.{l}.layer_norm1.weight` | `[D_v]` |
| `vision_tower.vision_model.encoder.layers.{l}.layer_norm1.bias` | `[D_v]` |
| `vision_tower.vision_model.encoder.layers.{l}.self_attn.q_proj.weight` | `[D_v, D_v]` |
| `vision_tower.vision_model.encoder.layers.{l}.self_attn.q_proj.bias` | `[D_v]` |
| `vision_tower.vision_model.encoder.layers.{l}.self_attn.k_proj.weight` | `[D_v, D_v]` |
| `vision_tower.vision_model.encoder.layers.{l}.self_attn.k_proj.bias` | `[D_v]` |
| `vision_tower.vision_model.encoder.layers.{l}.self_attn.v_proj.weight` | `[D_v, D_v]` |
| `vision_tower.vision_model.encoder.layers.{l}.self_attn.v_proj.bias` | `[D_v]` |
| `vision_tower.vision_model.encoder.layers.{l}.self_attn.out_proj.weight` | `[D_v, D_v]` |
| `vision_tower.vision_model.encoder.layers.{l}.self_attn.out_proj.bias` | `[D_v]` |
| `vision_tower.vision_model.encoder.layers.{l}.layer_norm2.weight` | `[D_v]` |
| `vision_tower.vision_model.encoder.layers.{l}.layer_norm2.bias` | `[D_v]` |
| `vision_tower.vision_model.encoder.layers.{l}.mlp.fc1.weight` | `[F_v, D_v]` |
| `vision_tower.vision_model.encoder.layers.{l}.mlp.fc1.bias` | `[F_v]` |
| `vision_tower.vision_model.encoder.layers.{l}.mlp.fc2.weight` | `[D_v, F_v]` |
| `vision_tower.vision_model.encoder.layers.{l}.mlp.fc2.bias` | `[D_v]` |
| `vision_tower.vision_model.post_layernorm.weight` | `[D_v]` |
| `vision_tower.vision_model.post_layernorm.bias` | `[D_v]` |
| `multi_modal_projector.linear_1.weight` | `[D, D_v]` |
| `multi_modal_projector.linear_1.bias` | `[D]` |
| `multi_modal_projector.linear_2.weight` | `[D, D]` |
| `multi_modal_projector.linear_2.bias` | `[D]` |

`{l}` runs over `0 … L_v − 1`. Linear weights are `[out, in]` and compute
`y = x·Wᵀ + b`, as in PyTorch's `nn.Linear`. SigLIP's pooling head
(`vision_model.head.…`) is not part of the layout, and Ster never reads it.

## Preprocessing: `preprocessor_config.json`

| Key | Contract |
|---|---|
| `image_processor_type` | `"SiglipImageProcessor"`. |
| `do_convert_rgb` | `true`. |
| `do_resize` | `true`. |
| `size` | `{"height": S, "width": S}`, equal to `vision_config.image_size`. |
| `resample` | Pillow's filter number. Use `2` (bilinear). Ster also reads `3` (bicubic, `a = −0.5`). |
| `do_rescale` | `true`. |
| `rescale_factor` | A positive number. Zrodlo writes `1/255` as the JSON number `0.00392156862745098`. |
| `do_normalize` | `true`. |
| `image_mean` | Three numbers, R, G, B. |
| `image_std` | Three positive numbers, R, G, B. |

The steps, in order:

1. **Decode** the file (PNG or JPEG) and convert it to 8-bit RGB. Alpha is
   dropped without compositing and gray is copied to all three channels,
   as Pillow's `convert("RGB")` does. Ster refuses files with 16-bit or
   float samples, because decoders round those to 8 bits in different
   ways. PNG pixels are exact. JPEG decoders can disagree in the last bit,
   so tests use PNG.
2. **Resize** to `S × S`, ignoring the aspect ratio. Use Pillow's antialiased
   two-pass resample on 8-bit samples (`Image.resize((S, S), resample)` with
   no box and no `reducing_gap`):
   - The horizontal pass runs first, then the vertical pass. A pass whose
     size does not change is skipped.
   - For an axis of input length `n` and output length `m`, let
     `scale = n / m` and `fs = max(scale, 1)`. The support is `1·fs` for
     bilinear and `2·fs` for bicubic.
   - For output index `x`, let `center = (x + 0.5)·scale`. Then
     `lo = max(trunc(center − support + 0.5), 0)` and
     `hi = min(trunc(center + support + 0.5), n)`.
   - Input `i` in `[lo, hi)` gets the weight `filter((i − center + 0.5) / fs)`.
     The weights are then divided by their sum.
   - Each weight becomes the integer `trunc(w·2²² ± 0.5)`, rounded away from
     zero.
   - An output sample is `clip8(2²¹ + Σ input·weight)` in 32-bit integers,
     where `clip8(v)` is `0` for `v ≤ 0`, `255` for `v ≥ 2³⁰`, and `v >> 22`
     otherwise.
   - The filters are bilinear `max(1 − |t|, 0)` and bicubic with `a = −0.5`.
3. **Rescale**: `v = f32(f64(u8) · rescale_factor)`.
4. **Normalise** in f32: `(v − f32(mean[c])) / f32(std[c])`.
5. **Lay out** as channels-first `[C, S, S]`, with rows top to bottom and
   columns left to right.

## Tower forward

For one image `x` of shape `[C, S, S]`:

1. **Patch embedding.** This is a stride-`P` convolution with a `P × P`
   kernel and no padding (`nn.Conv2d(C, D_v, P, stride=P, padding="valid")`).
   - Patch `(r, c)` covers rows `r·P … r·P+P−1` and columns
     `c·P … c·P+P−1`.
   - Patches are numbered row-major: index `r·G + c`.
   - A patch is flattened in the convolution's weight order: channel, then
     row in patch, then column in patch.
   - Output `[N, D_v]`: patch `n` times `patch_embedding.weight` reshaped to
     `[D_v, C·P·P]` and transposed, plus `patch_embedding.bias`.
2. **Positions.** Add row `n` of `position_embedding.weight` to patch `n`.
   There is no class token.
3. **Encoder layers** `l = 0 … L_v − 1`. Each layer is pre-norm and uses
   LayerNorm with a learned weight and bias:
   - `h = h + out_proj(attention(layer_norm1(h)))`
   - `h = h + fc2(act(fc1(layer_norm2(h))))`, where `act` is `hidden_act`.
   - Attention is bidirectional over the image's `N` patches, with no mask
     and no rotary.
   - Each of `A_v` heads takes its `D_v / A_v` contiguous columns of
     `q_proj`, `k_proj` and `v_proj`.
   - The scores are `q·kᵀ · (D_v / A_v)^−½`. Ster computes the scores and the
     softmax in f32.
   - The heads are concatenated in head order before `out_proj`.
4. **Post-norm.** Apply `post_layernorm`, giving `[N, D_v]`. This is SigLIP's
   `last_hidden_state`. The features use every patch and the last layer.
5. **Projector.**
   `features = linear_2(act(linear_1(post_layernorm output)))`, giving
   `[N, D]`. Here `act` is `projector_hidden_act`. There is no scaling after
   the projector.

## Image tokens in the text stream

- **Tokens per image.** Each image is `N` consecutive copies of
  `image_token_id`. There are no begin-of-image or end-of-image tokens and no
  separator.
- **Placement.** The runs for all of a sequence's images come first, in image
  order. Everything the text encodes to follows, including BOS and any chat
  template markup: `[img₁ × N][img₂ × N]…[BOS][text…]`. This is PaliGemma's
  layout. Ster inserts the ids itself; no placeholder string goes through the
  tokenizer.
- **Splicing.** After the token-embedding lookup and before the first decoder
  layer, the embedding at the `k`-th position holding `image_token_id`
  (counted row-major across the batch) is replaced by row `k` of the
  concatenated features of that batch's images, in order. The model's
  `embed_tokens` row for `image_token_id` is never used at those positions.
  The number of such positions must equal the image count times `N`.
  Otherwise Ster refuses the pass.
- **Positions.** Image tokens take ordinary positions `0 … N·images − 1`. The
  rotary embedding and the causal mask apply to them unchanged.
- **Loss.** Image-token positions are never targets. Ster's SFT scores the
  completion only. Zrodlo's pretraining scores the text after the image
  tokens.

## Ster commands

`ster generate --image`, SFT, DPO, reward, decision and GRPO training read
the images their inputs name; steering-vector training, `extract`,
`converse` and `tune evaluate` refuse them. What each command does with an
image is in [Ster commands that read images](vision/commands.md).

## Refusals

Ster refuses each of these and names the file, the key or tensor, and what it
found:

- an image request on a checkpoint without `vision_config`;
- a missing or mistyped `vision_config`, `image_token_id` or
  `projector_hidden_act` key;
- an unsupported activation, `model_type` or `resample`;
- `image_size` not divisible by `patch_size`, or `hidden_size` not divisible
  by `num_attention_heads`;
- `image_token_id` of 0, or one outside the vocabulary;
- a missing or mis-shaped tensor;
- a missing `preprocessor_config.json`, or one whose `size` differs from
  `image_size`;
- an image file that cannot be read or decoded;
- a prompt whose text already encodes to `image_token_id`;
- an image-token count that differs from the image features.

Refusals about the image paths are `ster.model.vision.*`, listed on
[errors/model.md](../errors/model.md). Refusals about config keys are
`ster.model.config.settings-*` and `ster.model.config.key-mistyped`, listed
on [errors/model-config.md](../errors/model-config.md). Refusals about
tensors are `ster.model.weights.*`, listed on
[errors/model.md](../errors/model.md).
