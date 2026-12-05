# Unreleased: tuning

Part of the [changelog](../../../../CHANGELOG.md).

- Every `ster tune` trainer (`sft`, `dpo`, `bipo`, `reward`, `grpo`,
  `decide`) trains data-parallel across processes started with
  `--world-size`, `--world-rank`, `--rendezvous` and `--rank-timeout` (the
  `worldSize`, `worldRank`, `rendezvous` and `rankTimeout` fields of `ster
  request`): each rank takes a disjoint shard of every step's batch, chosen
  from the step and the rank, the ranks average their gradients in a ring
  all-reduce over TCP (over NCCL on CUDA in a build with the new `nccl`
  feature), and every rank takes the same AdamW step. Rank 0 alone writes
  the checkpoints and the artifact, and a checkpoint's fingerprint records
  the world size. A rank that fails or waits past `--rank-timeout` fails
  every rank naming it: the new functionality `ster.tune.ranks` declares
  `rank-outside`, `rendezvous-unbound`, `rendezvous-unreachable`,
  `ranks-missing`, `world-disagrees`, `rank-twice`, `rank-failed`,
  `rank-silent`, `ranks-diverge` and `collective-failed`
  ([distributed training](../../../guide/tuning/distributed.md)).
- `--full` on `ster tune sft`, `dpo`, `grpo` and `decide` trains every base
  weight in f32 instead of adapters and writes `--output` as a checkpoint
  directory of the source's shape; across ranks the AdamW moments are sharded
  (ZeRO stage 1), each rank stepping the weights it owns and gathering the
  others'. The new functionality `ster.tune.full` declares `full-precision`,
  `full-reference` (GRPO's KL with `--full`), `full-stale` (a decoder that
  copied a weight when it was built), `full-gguf` and `full-unstored`.
  `--rank` and `--alpha` are no longer required with `--full`.
- A full-parameter run splits every attention and feed-forward projection
  across `--tensor-parallel T` adjacent ranks (Megatron-LM's column and row
  splits, Mixtral's experts each split alike) and, with
  `--shard-parameters`, stores only each data-parallel rank's shard of every
  projection, gathered when a pass reads it and its gradient sent to the
  rank that stores it (ZeRO stage 3). The ranks form a `data × tensor` mesh,
  rank `t + T · d`, with a ring per group. Checkpoints hold the f32 master
  weights and moments put together whole on rank 0, or with
  `--sharded-checkpoint` one file per rank beside a manifest; the cast to
  the source's dtype happens only when `--output` is written. `ster tune
  grpo --full` samples through `--rollout-server` (with
  `--weights-token-env` and `--rollout-weights`), pushing the policy before
  each step's rollouts, and measures its KL against `--reference local` or
  `--reference URL`; each rollout carries its policy version and sampling
  log-probabilities. The new functionalities `ster.tune.parallel`
  (`mesh-indivisible`, `split-disagrees`, `parallel-unfull`,
  `tp-unsplittable`, `tp-indivisible`, `parallel-unreached`,
  `sharded-sampling`, `parallel-external`) and `ster.tune.remote`
  (`remote-unreachable`, `remote-refused`, `remote-answer`,
  `weights-token-absent`, `remote-images`, `remote-version`,
  `remote-unfull`) declare how they fail; `full-reference` now asks for a
  reference rather than `--beta 0`
  ([distributed training](../../../guide/tuning/distributed.md)). Written
  and read, not built or run here.

- Every `ster tune` trainer, `ster generate` and `ster serve` take
  `--attention-query-tile` and `--attention-key-tile`, which compute every
  attention in tiles with an online softmax (FlashAttention's forward,
  FlashAttention-2's backward, in Candle's own operations) and never form the
  score matrix or a `sequence²` mask: a padded batch is masked per row from
  its length, and a decoding step attends over the cache's keys tile by tile.
  The trainers also take `--checkpoint-activations`, which keeps only each
  layer's input during a training pass and reruns the layer in the backward
  pass. Both match the run without them to floating-point tolerance, masks,
  windows, sinks, ALiBi, softcaps and grouped queries included. Tiles over an
  attention they do not compute (Inkling's, DeepSeek-V4's compressed one, the
  sparse indexers) are refused (`tiles-unsupported`), as is checkpointing a
  model whose layers pass streams, keys or a shortcut past the hidden state,
  and either flag on a T5 checkpoint (`ster.model.memory`).
  `tests/tuning/memory/tiles.sh` and `checkpointing.sh` compare real runs with
  and without each flag. Written and read, not built or run here.

- `--examples` of `ster tune sft` and `ster tune evaluate` reads
  the example sets other trainers publish, a JSON list or JSON Lines of rows:
  OpenAI's fine-tuning `messages` and legacy `prompt`/`completion` rows
  (`openai-fine-tuning`), ShareGPT's `conversations` (`sharegpt`) and Alpaca's
  `instruction`, `input` and `output` (`alpaca`). A conversation of more than
  one exchange, with `tool` turns, `reasoning_content` or `tool_calls` (and the
  row's `tools`) is one example in the Wisent chat format, also inside
  `{"examples": [...]}`: every assistant turn is a target, the rest context,
  and `--reasoning-loss mask` makes the reasoning context too
  ([chat-format](../../../guide/models/chat-format.md)); one with no
  assistant turn or a late system turn is refused
  (`example-conversation-unfit`, now naming why), as is a row of no known
  form (`example-row-unknown`, naming its fields). GRPO answers an
  environment's observation after a tool call as a `tool` turn.

- Device failures in a training step say which phase failed (forward and
  loss, or gradients and update) and the learning rate; the raw device
  answer moves to the observed state. A step that summed no loss, a GRPO
  group of fewer than two conversations or a conversation without turns, and
  logits read from a pass that projected none are refused by declared causes
  where `expect`s leaned on other functions' invariants.
- A tensor the device cannot allocate, a score it cannot compute and an
  optimizer step it cannot take are refused with the cause `ster.tensor`
  declares for Candle's error kind (`device-refused`, exit 69, for an
  accelerator out of memory or a failed kernel; `dtype-unsupported`;
  `tensors-misbuilt` and the other defects of Ster's own tensors), naming the
  tensor and its shape, what was scored, or the step, its phase, its learning
  rate and its trained tensors. `step-failed`, `score-failed` and
  `tensor-unallocatable`, which said "most often out of memory" whatever
  Candle's kind, are removed. A refusal declared at a command's end names
  the command (`running \`ster tune dpo\``, `ster request tune/dpo`) as its
  step and shows the context lines above Candle's error as where it was
  raised, where it used to take those lines as its step.
- A reward artifact without its head, met while scoring, and an adapter
  merging no projection are refused through their declared causes
  (`ster.lora.artifact.head-missing`, `targets-none` or `layers-none`)
  where the run used to stop on an assertion.
- A sidecar no Ster trainer writes is refused through the cause of what it
  declares, where one cause (`declaration-invalid`) carried the site's
  sentence as its reason: `rank-zero`, `alpha-invalid`, `hidden-size-zero`,
  `targets-none`, `layers-none`, `target-repeated` and `layer-repeated`,
  each naming the sidecar and the weights it read.
  `tests/tuning/scales/sidecar.sh` provokes each.
- Merging, exporting and ablating refuse through causes of their own, where
  three causes took their reason and fix from the step as text: a reward
  model (`reward-unmergeable`, `reward-unexportable`), a GGUF checkpoint
  (`gguf-unmergeable`, `gguf-unexportable`, `gguf-unablatable`) and a
  projection stored fused or transposed (`fused-unexportable`,
  `transposed-unexportable`, `fused-unablatable`). `tests/tuning/scales/rewrite.sh`
  provokes the reward and GGUF ones for each step.
- A checkpoint position a resumed run cannot stand at is refused through
  the cause of its reason, where one cause (`position-inconsistent`) carried
  the site's sentence as its reason: a position past its pass
  (`position-past-pass`, naming the steps this run plans), a running report
  of another form (`running-report-foreign`), an epoch the report records no
  step of (`epoch-lossless`) and a run whose report holds no loss
  (`run-lossless`). `tests/tuning/runs/checkpoint.sh` provokes each.
- A checkpoint whose config states `num_hidden_layers` 0 is refused as
  `ster.lora.spec.layers-none` when adapters are placed on it, where training
  used to stop on an internal assertion.
- The tune catalogue's 105 declared tests exist: `tests/tuning/scales/settings.sh`,
  `examples.sh`, `objectives.sh`, `strength.sh`, `checkpoint.sh`,
  `reward.sh`, `adapters.sh` and `rewrite.sh` drive every provokable cause
  through the binary on the fixture, sharing `tests/tuning/harness.sh`;
  `tests/errors/untested.json` lists, and `docs/guide/errors.md` explains,
  the device-memory, clock, race and outside-scorer causes no local state
  provokes. Two declared causes nothing raised are gone (a runtime without
  adapters, a reward head unfit after the artifact was already checked).
- `ster vector evaluate --strengths` and `ster tune bipo` clamp the sequence
  limit to the model's context as every trainer does, where a pair past it
  reached the batched forward and failed there.
- `ster tune merge` names the model it was given once in its
  another-model refusal.
- `ster tune grpo` scores the policy and the reference on the logits divided
  by `--temperature`, the distribution every token was sampled from (as
  TRL's `GRPOTrainer` does), where it scored them at temperature 1 and the
  importance ratio and the k3 KL were not of the sampling policy. `--top-p`
  below 1 is refused (`nucleus-unscored`): a truncated nucleus samples from
  a distribution those log-probabilities do not describe.
- The GRPO advantage divides by the group's sample standard deviation
  (`n - 1`), the estimator of DeepSeekMath and TRL, where it divided by the
  population one.
- `ster tune grpo` measures each prompt for `--max-sequence` in the encoding
  it samples from — inside the chat template's markers when one applies —
  where it measured the raw text and admitted prompts whose first turn did
  not fit. It shuffles its prompts every iteration from `--seed`; a resumed
  run takes the same order.
- A pair set's pair may carry a `prompt`. `ster tune dpo`, `bipo` and
  `reward` render it as the user turn and each side as the answer (prompt
  then side without a chat template) and score only the answer's tokens.
  `--loss ipo` averages over those answer tokens and refuses a pair without
  a prompt (`ipo-prompt-absent`), where it divided by the whole text,
  question included. A reward set mixing prompted and bare pairs is refused
  (`reward-prompts-mixed`).
- A reward artifact records `pair_prompts` beside `chat_template`, and a
  GRPO run renders each completion it judges exactly that way, its head kept
  in the f32 it was trained in; it used to score the policy's own token ids
  under the policy's rendering and cast the head to the base's dtype. An
  artifact that records neither is refused (`rendering-unrecorded`), as is
  one whose model lost the template it was trained through
  (`rendering-lost`).
- A reward artifact records `pair_images`, whether any pair it trained on
  showed images, and a GRPO run's sampling now hands each step's prompts
  their images. The artifact encodes a prompt's images once per step through
  its own tower and scores every completion of that prompt with their tokens
  in front, `--rollout-batch` completions to a pass
  (`Runtime::forward_hidden_scored_image_rows`). A text-trained artifact is
  refused for prompts that show images (`reward-images-unshown`, which names
  the prompt and its image count); the length reward, an outside HTTP scorer
  and an environment are sent text alone. Tested in
  `tests/tuning/runs/reward.sh`.
- A GRPO checkpoint fingerprints a reward artifact by the digest of its
  safetensors file and sidecar, and a scorer or environment by its address,
  so a resume against a retrained artifact at the same path is refused.
- Every trainer takes `--max-grad-norm <NORM>`, clipping each step's whole
  gradient to that L2 norm before AdamW; it has no default, and left out the
  gradient is stepped unclipped. An unusable bound (`grad-norm-unusable`)
  and a non-finite gradient under clipping (`gradient-not-finite`) are
  refused.
- Checkpoints are flushed to the disk (`fsync` of every file and of the
  directories around each rename) before `latest` names them and before the
  predecessor is removed.
- `ster tune grpo --environment <URL>` and `ster converse --environment
  <URL>` play each conversation against an environment over HTTP: after every
  assistant turn it is posted `{"messages": [[role, text], ...]}` and answers
  `{"observation", "done", "reward"}`; the reward is the turn's and the
  observation the next user turn. Every malformed or failed answer is refused
  by a declared cause of `ster.tune.environment`; giving it beside
  `--user-model` is refused (`environment-with-user`).
- `ster tune grpo` samples in batches through the generation engine: the
  required `--rollout-batch N` is the most completions one forward pass
  samples, and the required `--kv-block-tokens` and `--kv-blocks` declare
  the key-value pool they sample through (`rolloutBatch`, `kvBlockTokens`,
  `kvBlocks` in a request). Every prompt's group in an optimizer step is
  played together, a turn at a time, simulated users' replies included; a
  completion takes a row the moment one ends, the completions of a prompt
  share its prompt pass and blocks, and rows join when their positions
  meet, so each row samples the tokens the unbatched path draws for its
  seed (its logits agree to the rounding a several-row product differs
  by). A reward artifact scores the turns `--rollout-batch` to a pass. A
  multi-turn run now gives each conversation a block of draws as long as
  its longest play (single-turn seeds are unchanged). `--rollout-batch 0`
  is refused (`rollout-batch-none`). `Runtime::sample_batch`,
  `Runtime::forward_hidden_scored_rows` and `RewardModel::score_turns` are
  the library side.
- `ster tune grpo` takes the RL recipe frontier labs train with, each part
  behind its own optional flag (fields of the same names in camelCase in a
  request), and with none of them trains exactly as before
  ([policy optimization](../../../guide/tuning/objectives/policy.md#the-per-token-objective)):
  `--updates-per-batch` and `--mini-batches` step several times on one
  rollout batch under PPO's clipped ratio against the log-probabilities of
  the weights that sampled it, `--clip-low` and `--clip-high` (DAPO's
  clip-higher when the upper bound is larger); `--aggregate token` is DAPO's
  token-level loss; `--advantage-scale none` is Dr. GRPO's unscaled
  advantage; `--ratio sequence` with `--sequence-clip-low` and
  `--sequence-clip-high` is GSPO's length-normalised sequence ratio, for
  mixture-of-experts stability; `--resample-uniform-groups` with
  `--groups-per-step` and `--max-extra-draws` is DAPO's dynamic sampling;
  `--overlong-buffer` and `--mask-truncated` are DAPO's overlong shaping and
  filtering; `--tis-cap` is truncated importance sampling between the
  trainer's and the sampler's log-probabilities (Yao et al. 2025). The
  report records `objective` and each iteration's `dropped_groups`. The new
  functionality `ster.tune.update` declares `update-count-none`,
  `updates-unclipped`, `clip-unusable`, `clip-unused`,
  `mini-batches-exceed-groups`, `tis-cap-unusable`, `overlong-buffer-unfit`,
  `checkpoint-mid-batch`, `resample-cap-reached`, `groups-uniform` and
  `truncated-all`. `GrpoOptions::objective` and `tune::Objective` are the
  library side.

- `ster tune dpo --loss kto|orpo|simpo`: KTO with `--desirable-weight` and
  `--undesirable-weight`, ORPO with `--lambda` and SimPO with `--gamma`,
  the last two reading no reference. A loss's own setting is required, one
  another loss reads is refused, and the report records all four
  (`loss-setting-missing`, `loss-setting-unusable`, `loss-setting-unused`
  on `ster.tune.objective`). `tests/tuning/verbs/preference.sh`. Not built
  or run here.

- Every adapter trainer takes `--rank-stabilized` (rsLoRA, scale
  `alpha / sqrt(rank)`) and `--dora` (weight-decomposed adapters with a
  trained magnitude per output row). The sidecar records each only when
  on; loading, merging (exact for DoRA), PEFT export (`use_rslora`,
  `use_dora`, `lora_magnitude_vector`) and `tune inspect` honour both.
  `tests/tuning/verbs/variants.sh`. Not built or run here.

- `ster tune distill` answers the examples' prompts with the model steered
  by `--vector`s, writes the answers to `--distilled` and trains adapters
  on them as `tune sft` does, the steering recorded at `train.distill`
  (`ster.tune.distill`, `tests/tuning/verbs/distill.sh`). Not built or run
  here.

- AdamW's weight decay, betas and epsilon are flags (`--weight-decay`,
  `--adam-beta1`, `--adam-beta2`, `--adam-epsilon`), Candle's defaults when
  left out, recorded as each report's `optimizer`
  (`optimizer-setting`, `tests/tuning/scales/settings.sh`). `tune sft`,
  `distill` and `dpo` score a held-out set every `--eval-every` steps and
  can `--keep best` (`tests/tuning/verbs/validation.sh`). `tune sft --pack`
  lays each forward's examples end to end in rows that attend within each
  example (`pack-*`, `tests/tuning/scales/packing.sh`). `--precision q8`
  and `q4` hold the base's projection weights in Ggml blocks while adapters
  train at f32 (`tests/tuning/scales/quantized.sh`). LoRA reaches routed
  experts (`expert_gate`, `expert_up`, `expert_down`, one adapter shared by
  a layer's experts) and Mamba mixers (`state_in`, `state_out`)
  (`tests/tuning/families/experts.sh`, `state.sh`). `ster tune import`
  reads a PEFT LoRA directory (`ster.tune.import`,
  `tests/tuning/export/import.sh`), and `ster tune reft` learns a DiReFT
  edit of one layer that `generate --intervention` applies
  (`ster.tune.reft`, `tests/tuning/verbs/reft.sh`). Not built or run here.
