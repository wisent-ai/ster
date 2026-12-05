# Supported model families

Ster loads local and Hugging Face checkpoints published as Safetensors
(unquantized, or GPTQ, AWQ or MXFP4 quantized and dequantized as they are
mapped: [quantized checkpoints](../quantized.md))
  whose `model_type` is `llama`, `mistral`, `mixtral`, `qwen2`, `qwen2_moe`,
  `qwen3`, `qwen3_moe`, `phi`, `phi3`, `granite`, `granitemoe`, `stablelm`,
  `starcoder2`, `cohere`, `cohere2`, `nemotron`, `olmo`, `olmo2`, `olmo3`,
  `olmoe`, `exaone4`, `internlm3`, `seed_oss`, `arcee`, `ernie4_5`,
  `minicpm`, `orion`, `glm`, `glm4`, `gpt_neox`, `gptj`, `gpt2`,
  `gpt_bigcode`, `opt`, `bloom`, `falcon`, `mpt`, `deepseek_v2`,
  `deepseek_v3` (also inside `kimi_k25`), `minicpm3`, `mamba`, `falcon_mamba`, `glm4_moe`,
  `internlm2`, `exaone`, `jamba`, `hunyuan_v1_dense`, `mamba2`, `bamba`,
  `gpt_oss`, `lfm2`, `ernie4_5_moe`, `dbrx`, `phimoe`, `hunyuan_v1_moe`,
  `telechat`, `lfm2_moe`, `granitemoehybrid`, `nemotron_h`, `jais2`,
  `bailing_moe`, `bailing_hybrid`, `sarvam_moe`, `sarvam_mla`, `cohere2_moe`, `deepseek`, `ministral3` (also inside `mistral3`), `llama4_text` (also inside `llama4`), `qwen3_5_text` and `qwen3_5_moe_text` (also inside `qwen3_5` and `qwen3_5_moe`), `afmoe`, `nemotron_h_puzzle`, `chatglm`, `laguna`, `longcat_flash_ngram` (also a config that names only `LongcatFlashNgramForCausalLM`), `muse_glimmer_text` (also inside `muse_glimmer`), `plamo3`, `hrm_text`, `inkling_text` (also inside `inkling_mm_model`), `deepseek_v4`, `glm5_next_text` (also inside `glm5_next`), `hy_v4` (in its release tensor names or Transformers'), `dots3_note` (sparse-indexed latent attention on its `full_attention` layers, its own narrower latent attention through `sliding_window_size` on its `sliding_attention` layers, both with `k_rope_only_layernorm`, `apply_mla_qkv_lora_rescale` and a headwise `g_proj` gate; the image and audio towers are never mapped), `minimax_m3_vl_text` (inside `minimax_m3_vl` below `language_model`, or a config that names only `MiniMaxM3SparseForCausalLM`: every feed-forward is SwiGLU-OAI clamped by `swiglu_limit` with the gate sharpness `swiglu_alpha`, every norm is Gemma's, and the `sparse_attention_freq` layers run MiniMax Sparse Attention, each key-value group attending only the `sparse_topk_blocks` blocks of `sparse_block_size` keys its block indexer ranks highest, its own and `sparse_local_block` local blocks among them; the vision tower is never mapped), `TeleFLM`, `falcon_h1`, `qwen3_next`, `kimi_linear` (also inside `kimi_k3`), `minimax_m2`, `minimax_text_01` (or `minimax`), `zamba2`, `step3_text` (also inside `step3_vl`), `step3p5`, `k2_horizon`, `longcat_flash`, `mimo`, `mimo_v2_flash`, `mimo_v2`, `mellum`, `flex_olmo`, `granite_swa`, `granitemoe_swa`, `granitemoeshared`, `glm4_moe_lite`, `glm_moe_dsa`, `deepseek_v32`, `axk1`, `iquestcoder`, `iquestloopcoder`, `hyperclovax` (also inside `hyperclovax_vision_v2`), `apertus`, `exaone_moe`, `solar`, `step1`, `telechat3`, `param2moe`, `PanguEmbedded`, `pangu_ultra_moe`, `olmo_hybrid`, `hy_v3`, `nanbeige`, `nemotron-nas`, `smollm3`, `gemma`, `gemma2`, `vaultgemma`, `gemma3_text`, `gemma3n_text` (also inside `gemma3n`), `gemma4_text` or `gemma4_unified_text` (also inside `gemma4` and `gemma4_unified`), with the
  rotation read from
  `rope_theta` and `rope_scaling` or from Transformers 5's `rope_parameters`.
  OLMo, OLMoE and DBRX clamp
  every query, key and
  value component to `clip_qkv`; PhiMoE routes two experts per token by
  SparseMixer. GPT-OSS
  adds a learned sink logit per head to every attention softmax and routes
  over biased experts with a clamped gate (`swiglu_limit`); OpenAI's own
  MXFP4-quantized checkpoints load, dequantized as they are mapped, and so
  do their BF16 exports.
  LFM2 replaces attention on most layers with a gated short convolution
  (`conv.in_proj` to `B`, `C`, `x`; a causal depthwise `conv` over `B·x`
  spanning `conv_L_cache` positions; `C` times its output; `conv.out_proj`)
  and keeps attention with per-head norms on `full_attn_idxs`; adapter
  training on it is refused.
  Coverage is measured
  against vLLM's list of text-only architectures; every architecture on it
  that Ster does not load is tracked with what the decoder lacks for it.
  Mamba and Falcon-Mamba replace attention with a selective state-space
  mixer (`in_proj`, a causal depthwise `conv1d`, `x_proj`, `dt_proj`,
  `A_log`, `D`, `out_proj`, scanned token by token and carried between
  decode steps); Jamba interleaves that mixer, with weighted norms on its
  step and matrices, with position-free attention, and gives every layer a
  feed-forward, routed on its expert layers. Mamba-2 uses the structured
  multi-head mixer (`in_proj` to gate, stream, `B`, `C` and a step per head,
  `conv1d`, `dt_bias`, `A_log`, `D`, a gated RMS `norm` per group,
  `out_proj`), and Bamba interleaves it with attention on
  `attn_layer_indices` and a feed-forward after every layer. Configs written
  with Python's `Infinity`, `-Infinity` or `NaN` are read with those as
  unstated. These state-space models are steered like any
  other model, and adapter training on them is refused because their
  state-space layers have no attention or feed-forward projection. Gemma 3's
  image-text checkpoints (`model_type` `gemma3`) load as their `text_config`
  language model, read from below `language_model`; the vision tower is
  never mapped. Every
  other family is a rotary, grouped-query decoder with what its config
  adds read from the config itself: a stated `head_dim` (attention wider or
  narrower than the residual stream), RMS or LayerNorm norms (with a bias
  for StableLM, Starcoder2, Phi-2, Nemotron and Orion, without for Cohere,
  with neither scale nor bias for OLMo 1, offset from one for Gemma and
  Nemotron), query and key norms per head (Qwen3,
  Gemma 3, Cohere's `use_qk_norm`, StableLM's `qk_layernorm`) or over the
  whole projection (OLMo 2 and 3, OLMoE), projection bias (`attention_bias`,
  `use_qkv_bias`, `use_bias`, `mlp_bias`, Phi-2's biased head), a gated
  feed-forward, a plain one (Starcoder2's `c_fc` and `c_proj`, Phi-2's `fc1`
  and `fc2`, Nemotron's squared ReLU) or a mixture of experts (Mixtral,
  Qwen2-MoE with its gated shared expert, Qwen3-MoE, OLMoE, GraniteMoE,
  DeepSeek with its shared experts, sigmoid scores, group-limited routing
  and `e_score_correction_bias`: a router picks `num_experts_per_tok`
  experts per token, renormalised when the family does, with Qwen's
  `mlp_only_layers` and `decoder_sparse_step` and DeepSeek's
  `first_k_dense_replace` layers kept dense), DeepSeek's and MiniCPM3's
  multi-head latent attention (low-rank query and key-value bottlenecks, a
  rotated key part shared by every head, values narrower than queries),
  sequential or parallel blocks (Cohere, Phi-2,
  StableLM's `use_parallel_residual`),
  sliding-window attention on the layers `sliding_window`,
  `max_window_layers`, `sliding_window_pattern` or `layer_types` name,
  Phi-3's fused `qkv_proj` and `gate_up_proj`, GLM's fused `gate_up_proj`,
  GPT-2's, GPT-BigCode's and MPT's stacked `c_attn`/`Wqkv` and GPT-NeoX's,
  BLOOM's and Falcon's `query_key_value` grouped by key-value head (split at
  load, and merged back row by
  row by `ster tune merge`), GPT-2's `Conv1D` weights stored inputs-first,
  positions as rotation, a learned table (GPT-2, GPT-BigCode, OPT, MPT
  without ALiBi) or ALiBi (BLOOM, MPT, Falcon's `alibi`), BLOOM's norm after
  the embedding, Falcon's new decoder architecture with `ln_attn` and
  `ln_mlp`, each family's own tensor paths
  (GPT-NeoX's `gpt_neox.layers` and `embed_out`, GPT-J's and GPT-2's
  `transformer.h`, OPT's `model.decoder.layers`, checkpoints saved without
  that root), parallel blocks with one norm or two, OLMo 2's
  and EXAONE 4's norms after each sublayer instead of before it, GLM-4's
  `post_self_attn_layernorm` and `post_mlp_layernorm`, Granite's and
  MiniCPM's embedding, residual and logit multipliers, Granite's attention
  multiplier, Cohere's `logit_scale`, interleaved rotation (Cohere, GLM,
  ERNIE 4.5, GPT-J), unrotated
  layers (SmolLM3's `no_rope_layers`, Cohere 2's global layers), rotation of
  only part of each head (`partial_rotary_factor`, GPT-NeoX's `rotary_pct`,
  GPT-J's `rotary_dim`), GPT-style key names (`n_embd`, `n_layer`, `n_head`,
  `n_positions`, `n_inner`, `rotary_emb_base`), `linear` rotary
  scaling and Phi-3's `longrope` (short factors within the original context,
  long ones past it), YaRN (`rope_scaling` of type `yarn`, with DeepSeek's
  `mscale_all_dim` sharpening the scores), and Gemma's `1 + weight` norms, scaled embedding, tanh
  GELU gate and tied embeddings, plus Gemma 2's and 3's post-attention and
  post-feed-forward norms, `query_pre_attn_scalar` and logit soft-capping,
  and Gemma 3's separate `rope_local_base_freq` on sliding-window layers. A
  checkpoint quantized another way than GPTQ, AWQ (GEMM) or MXFP4 (one that
  declares such a `quantization_config`) is refused with the sentence that names it, as is a config whose
  `hidden_act` (or `activation_function`) is not silu, gelu,
  gelu_pytorch_tanh, gelu_new, gelu_fast, relu or relu2, that rotates an odd
  or empty share of each head, whose `rope_scaling` is not `llama3`,
  `linear`, Phi-3's `longrope`, `yarn` or HunYuan's `dynamic` with an
  `alpha` (a fixed base of `rope_theta * alpha^(d / (d - 2))`), or that asks for a variant the decoder
  does not implement (GPT-2's `scale_attn_by_inverse_layer_idx`, OPT's
  post-norm `do_layer_norm_before: false` or `word_embed_proj_dim`, BLOOM's
  `apply_residual_connection_post_layernorm`). Adapter targets a family has
  no projection for (the gate of a plain feed-forward, every feed-forward
  projection of a mixture of experts, the key, value and bottlenecked query
  of latent attention, anything on a state-space model) are refused before
  any adapter is built.
