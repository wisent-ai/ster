# Ster commands that read images

Part of [image input](../vision.md): how each command reads, trains on or
refuses the images a request, an example, a pair or a prompt names.

- `ster generate --model DIR --prompt TEXT --image PATH [--image PATH …]`
  preprocesses each image and places its tokens before the encoded prompt,
  then samples. `--image` cannot be combined with `--prompts`, `--system`,
  `--vector` or `--cert-policy`.
- An SFT example (`ster tune sft`) may carry images:
  `{"prompt": "…", "images": ["a.png"], "completion": "…"}`. This works in
  Ster's own `{"examples": […]}` set and in JSON Lines rows of prompt and
  completion.
  - Paths resolve relative to the example file.
  - The image tokens count toward the sequence limit, and the completion
    boundary moves past them.
  - A batch's images are encoded together, in row order.
- Fine-tuning trains the decoder's adapters on the image features. With
  `--train-vision projector` it also places LoRA adapters, at the same
  `--rank` and `--alpha`, beside `multi_modal_projector.linear_1` and
  `linear_2`. With `--train-vision tower` it also adapts every tower layer's
  `self_attn.q_proj`, `k_proj`, `v_proj`, `out_proj`, `mlp.fc1` and
  `mlp.fc2`.
  - A vision adapter computes `scale · x·aᵀ·bᵀ` beside its linear on every
    pass, with `a: [rank, inputs]` and `b: [outputs, rank]`.
  - The artifact stores it as `{module}.a` and `{module}.b`, where
    `{module}` is the stored module path (for example
    `multi_modal_projector.linear_1`). The sidecar lists the modules in
    `vision_modules`.
  - `--adapter` attaches the adapters. `ster tune merge` folds each into
    `{module}.weight` and copies `preprocessor_config.json`.
  - PEFT export refuses an artifact with vision adapters.
  - `--train-vision` cannot be combined with `--full`.
- A contrastive pair may carry `"images": [...]` beside its prompt and
  sides. Both sides read the images before their prompt.
  - `PairSet::load` reads relative paths from the set's directory and makes
    them absolute, so a pair keeps its images when a set is merged, drawn
    from or saved elsewhere.
  - `ster tune dpo` (DPO and IPO) and `ster tune reward` pass the images
    through every forward and take `--train-vision`. DPO's frozen reference
    reads the stored tower and projector without any vision adapter.
  - Steering-vector training, projection and curves, BiPO and the strength
    sweep read text only. They refuse a pair with images
    (`ster.model.vision.pair-images-unread`).
- A decision request may carry `"images": [...]` beside its `state`.
  - Every rendering of every question reads the images, and they sit in
    the shared run the request is read through once.
  - `ster decide`, calibration, the decision benchmark and
    `ster tune decide` (which takes `--train-vision`) all read them.
  - A calibration or benchmark control shows another example's state
    together with that example's own images.
  - Relative paths are read from the request or example file's directory.
    A request given inline (the desktop) or on standard input reads them
    from the working directory.
- A prompt set's entry may be `{"prompt": "…", "images": [...]}` instead of
  a string. Relative paths are read from the set's directory.
  - `ster tune grpo` (which takes `--train-vision`) encodes each prompt's
    images once per step and shows them on every assistant turn of every
    conversation in its group, before the turn's context.
  - The frozen reference reads them through the stored tower and
    projector. The policy's loss reads them through the vision adapters.
  - A reward artifact whose pairs showed images (its report's
    `pair_images`) encodes each prompt's images through its own tower and
    scores every completion with their tokens in front. One trained on
    pairs without images is refused for prompts that show any
    (`ster.tune.reward.images-unshown`).
  - A simulated user, the length reward, an outside HTTP scorer and an
    environment read the text alone; no image is ever posted.
  - `ster extract`, `ster converse` and `ster generate --prompts` read
    text only. They refuse a prompt with images
    (`ster.model.vision.prompt-images-unread`).
- `ster tune sft`, `dpo`, `reward`, `decide` and `grpo` record their images'
  SHA-256 in the `--resume` fingerprint, plus `train_vision` when it is
  set.
- `ster tune evaluate` reads no images. It refuses an example that names
  any, rather than reading the image tokens as text.
