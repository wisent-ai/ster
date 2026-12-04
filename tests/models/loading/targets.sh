#!/bin/sh
# Real test of the refusals of placing LoRA adapters on a model whose family
# cannot hold them (`<program>.model.adapters`), through the built binary and
# tiny random checkpoints downloaded from the Hugging Face Hub into this
# run's cache: GPT-2, whose feed-forward has no gate; Mixtral, whose
# feed-forward is experts; DeepSeek-V3, whose attention is latent; Mamba,
# whose blocks have no attention or feed-forward projection at all; and
# Qwen3-Next and MiniMax, whose blocks include linear-attention mixers.
# The families no tiny checkpoint is published for are the four-layer Llama
# fixture the program's `model fixture create` writes from
# docs/examples/model/fixture.json, its config.json rewritten with jq to the
# family's model_type and the keys that family reads; the product refuses the
# targets from the config before it maps a weight, so the fixture's own
# weights are never read as the other family's.
# `<program> tune sft` is refused each before anything is trained, with the whole
# sentence src/failures/model/weights/adapters.rs declares, and no artifact is
# written. What a downloaded checkpoint's family has (its targets, its mixers) is
# that checkpoint's, a hole in its refusal.
#
# Every command, its exit status and output go to the run's report.txt.
#
# Usage: tests/models/loading/targets.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
set -eu
cd "$(dirname "$0")/../../.."
. tests/support/names.sh
BIN=${BINARY:-.build/kompilator/debug/${OWN_ID}}
case "$BIN" in /*) ;; *) BIN="$PWD/$BIN" ;; esac
RUN="$(date -u +%Y%m%dT%H%M%SZ)-$$"
ROOT="$PWD/target/real-tests/models/targets-$RUN"
mkdir -p "$ROOT"
REPORT="$ROOT/report.txt"
OUT="$ROOT/adapter.lora.safetensors"
echo "revision: $(git --no-optional-locks rev-parse HEAD)$(git --no-optional-locks diff --quiet || echo ' (dirty)')" >"$REPORT"
echo "binary: $BIN" >>"$REPORT"
# The binary runs under this run's own home and temporary folder, never the operator's
# (tests/support/isolated.sh); its Hugging Face cache lies inside that home.
. tests/support/isolated.sh
export HF_HOME="$ROOT/home/huggingface"
TRAIN="--rank 2 --alpha 4 --epochs 1 --learning-rate 0.001 --accumulation 1 --warmup-steps 0 --max-sequence 32 --batch-size 1 --seed 1"

fail() {
  echo "FAIL: $*" | tee -a "$REPORT" >&2
  exit 1  # https://pubs.opengroup.org/onlinepubs/9799919799/functions/exit.html
}
passed() { echo "ok: $1" >>"$REPORT"; }
# sft EXPECTED MODEL TARGETS: train on MODEL with TARGETS, expecting EXPECTED.
sft() {
  set +e
  # shellcheck disable=SC2086
  out=$(isolated "$BIN" tune sft --model "$2" --targets "$3" --examples docs/examples/tuning/examples.json \
    --output "$OUT" $TRAIN 2>"$ROOT/stderr" </dev/null)
  status=$?
  set -e
  err=$(unwaited <"$ROOT/stderr")
  printf '$ '"${OWN_ID}"' tune sft --model %s --targets %s\nexit: %s\nstderr: %s\n\n' "$2" "$3" "$status" "$err" >>"$REPORT"
  [ "$status" -eq "$1" ] || fail "tune sft on $2 exited $status, expected $1: $err"
  [ ! -e "$OUT" ] || fail "a refused run wrote $OUT"
}
# said PART...: the last command's standard error is the whole refusal: the one PART, or
# the PARTs with the checkpoint's words between them (holed, tests/support/isolated.sh).
said() {
  holed "$err" "$@" || fail "expected the refusal '$*' (its holes the checkpoint's words), got: $err"
}
# steer_instead MODEL: the fix of a family that holds no adapters (STEER_INSTEAD).
steer_instead() {
  printf '%s' "steer this model with a steering vector (\`$OWN_PROGRAM vector train --model $1\`), or train adapters on a checkpoint of a family with attention projections on every layer"
}
# family NAME JQ: a copy of the fixture at $ROOT/NAME whose config.json is
# the fixture's through JQ, its path in $COPY.
family() {
  COPY="$ROOT/$1"
  cp -R "$ROOT/base" "$COPY"
  jq "$2" "$ROOT/base/config.json" >"$COPY/config.json"
}
# unadaptable NAME JQ WHY FEATURE: query adapters on family NAME (the
# fixture's config through JQ) are refused, exit 1, because WHY, the
# config giving the family FEATURE.
unadaptable() {
  family "$1" "$2"
  sft 1 "$COPY" query
  said "Error: placing LoRA adapters on $COPY: $3; $OWN_NAME steers it but trains no adapters on it; observed: the family's $4; targets asked for: query; fix: $(steer_instead "$COPY")"
}
# absent NAME JQ TARGET WHY CHOICES: TARGET adapters on family NAME are
# refused as usage, exit 2, because WHY, naming the CHOICES it has.
absent() {
  family "$1" "$2"
  sft 2 "$COPY" "$3"
  said "Error: placing LoRA adapters on $COPY: this model has no single $3 projection to adapt because $4; observed: targets this model has: $5; targets asked for: $3; fix: choose adapter targets among $5 with --targets"
}

cp docs/examples/model/fixture.json docs/examples/model/config.json docs/examples/model/vocabulary.json "$ROOT/"
# Setup: the fixture every family copy below starts from.
isolated "$BIN" model fixture create --from "$ROOT/fixture.json" --output "$ROOT/base" >>"$REPORT" 2>&1 \
  || fail "the fixture could not be written"

a_target_the_model_lacks_is_refused() {
  sft 2 hf-internal-testing/tiny-random-gpt2 gate
  said "Error: placing LoRA adapters on hf-internal-testing/tiny-random-gpt2: this model has no single gate projection to adapt because its feed-forward has no gate; observed: targets this model has: query, key, value, output, up, down; targets asked for: gate; fix: choose adapter targets among query, key, value, output, up, down with --targets"
  passed a_target_the_model_lacks_is_refused
}

a_feed_forward_target_of_experts_is_refused() {
  model=hf-internal-testing/tiny-random-MixtralForCausalLM
  sft 2 "$model" gate
  said "Error: placing LoRA adapters on $model: this model has no single gate projection to adapt because its feed-forward is a mixture of experts, one gate, up and down projection per expert (expert_gate, expert_up and expert_down adapt every routed expert of a layer with one shared adapter); observed: targets this model has: " \
    "; targets asked for: gate; fix: choose adapter targets among " " with --targets"
  passed a_feed_forward_target_of_experts_is_refused
}

a_latent_attention_target_is_refused() {
  model=hf-internal-testing/tiny-random-DeepseekV3ForCausalLM
  sft 2 "$model" query
  said "Error: placing LoRA adapters on $model: this model has no single query projection to adapt because its attention is latent (DeepSeek's low-rank query and key-value), with no query, key or value projection of the head width; observed: targets this model has: " \
    "; targets asked for: query; fix: choose adapter targets among " " with --targets"
  passed a_latent_attention_target_is_refused
}

a_model_that_trains_no_adapters_is_refused() {
  model=hf-internal-testing/tiny-random-MambaForCausalLM
  sft 1 "$model" query
  said "Error: placing LoRA adapters on $model: this model's blocks are state-space mixers (Mamba) with no attention or feed-forward projection to adapt; adapters on it sit on the mixers' input and output projections (state_in, state_out) alone; observed: the family's " \
    "; targets asked for: query; fix: adapt the mixers with --targets state_in,state_out, or steer this model with a steering vector (\`$OWN_PROGRAM vector train --model $model\`)"
  passed a_model_that_trains_no_adapters_is_refused
}

a_delta_rule_model_is_refused() {
  model=hf-internal-testing/tiny-random-Qwen3NextForCausalLM
  sft 1 "$model" query
  said "Error: placing LoRA adapters on $model: this model's blocks include gated delta-rule mixers (Qwen3-Next's and Kimi-Linear's linear attention) with no attention projection to adapt on every layer; $OWN_NAME steers it but trains no adapters on it; observed: the family's " \
    "; targets asked for: query; fix: $(steer_instead "$model")"
  passed a_delta_rule_model_is_refused
}

a_lightning_attention_model_is_refused() {
  model=hf-internal-testing/tiny-random-MiniMaxForCausalLM
  sft 1 "$model" query
  said "Error: placing LoRA adapters on $model: this model's blocks include lightning-attention mixers (MiniMax-Text-01's and Ling 2.5's linear attention) with no attention projection to adapt on every layer; $OWN_NAME steers it but trains no adapters on it; observed: the family's " \
    "; targets asked for: query; fix: $(steer_instead "$model")"
  passed a_lightning_attention_model_is_refused
}

a_short_convolution_model_is_refused() {
  unadaptable lfm2 '.model_type = "lfm2" | .conv_L_cache = 3 | .full_attn_idxs = [1, 3]' \
    "this model's blocks include short-convolution mixers (LFM2) with no attention projection to adapt on every layer" \
    "short-convolution layers: 0, 2"
  passed a_short_convolution_model_is_refused
}

a_model_of_per_layer_plans_is_refused() {
  unadaptable deci '.model_type = "nemotron-nas" | .block_configs = [range(4) | {"attention": {"n_heads_in_group": 2}, "ffn": {"intermediate_size": 128}}]' \
    "this model's layers differ in key-value heads and feed-forward width, and some have neither (DeciLM's block_configs), so no projection has one shape on every layer" \
    "block_configs: 4 per-layer plans"
  passed a_model_of_per_layer_plans_is_refused
}

a_shortcut_experts_model_is_refused() {
  unadaptable longcat '.model_type = "longcat_flash" | .num_layers = 2 | .kv_lora_rank = 16 | .qk_nope_head_dim = 8 | .qk_rope_head_dim = 8 | .v_head_dim = 16 | .n_routed_experts = 4 | .num_experts_per_tok = 2 | .expert_ffn_hidden_size = 32' \
    "this model's layers each hold two attention and feed-forward pairs beside shortcut-connected experts (LongCat-Flash), so no projection sits at one name per $OWN_NAME layer" \
    "shortcut-connected experts: 4 routed"
  passed a_shortcut_experts_model_is_refused
}

a_model_running_its_layers_twice_is_refused() {
  unadaptable nanbeige '.model_type = "nanbeige" | .num_loops = 2' \
    "this model runs its layers more than once (Nanbeige's num_loops, IQuest-LoopCoder's loop_num, HRM-Text's H_cycles and L_cycles), so one adapter would correct every pass of its layer" \
    "loops: 4 stored layers run 2 times"
  passed a_model_running_its_layers_twice_is_refused
}

a_hyper_connected_model_is_refused() {
  unadaptable hy-v4 '.model_type = "hy_v4" | .kv_lora_rank = 16 | .q_lora_rank = 16 | .qk_nope_head_dim = 8 | .qk_rope_head_dim = 8 | .v_head_dim = 16 | .n_routed_experts = 4 | .num_experts_per_tok = 2 | .moe_intermediate_size = 32 | .hc_mult = 4' \
    "this model's residual is several hyper-connected streams (DeepSeek-V4's and GLM-5-Next's hc_mult), which no adapter on one sublayer's projection sees whole" \
    "hyper-connected residual streams: 4"
  passed a_hyper_connected_model_is_refused
}

an_inkling_model_is_refused() {
  unadaptable inkling '.model_type = "inkling_text" | .local_layer_ids = [1, 3] | .route_scale = 1 | .rel_extent = 16 | .swa_num_attention_heads = 4 | .swa_num_key_value_heads = 2 | .swa_head_dim = 16 | .sliding_window_size = 16 | .d_rel = 4 | .conv_kernel_size = 3 | .n_routed_experts = 4 | .n_shared_experts = 1 | .num_experts_per_tok = 2 | .moe_intermediate_size = 32' \
    "this model's attention and feed-forward are Inkling's own (wq_du, wk_dv, wv_dv, wo_ud, w13_dn, w2_md behind short convolutions), which $OWN_NAME's adapters do not attach to" \
    "Inkling sliding-window layers: 1, 3"
  passed an_inkling_model_is_refused
}

a_bottlenecked_query_is_refused() {
  absent step3 '.model_type = "step3_text" | .share_q_dim = 32 | .moe_num_experts = 4 | .num_experts_per_tok = 2 | .moe_intermediate_size = 32' query \
    "its query passes a bottleneck and a norm (Step3's q_proj and inter_norm) before wq" \
    "key, value, output"
  passed a_bottlenecked_query_is_refused
}

an_attention_target_of_two_head_shapes_is_refused() {
  absent gemma4 '.model_type = "gemma4_text" | .global_head_dim = 32 | .layer_types = ["sliding_attention", "full_attention", "sliding_attention", "full_attention"] | .rope_local_base_freq = 10000 | .sliding_window = 16' query \
    "its full-attention layers' heads differ from its sliding-window layers' in count or width (Gemma 4's global_head_dim, MiMo-V2's swa_num_key_value_heads, Step 3.5's attention_other_setting, Dots3-Note's swa_* latent attention)" \
    "gate, up, down"
  passed an_attention_target_of_two_head_shapes_is_refused
}

a_value_of_value_experts_is_refused() {
  absent k2 '.model_type = "k2_horizon" | .num_experts = 4 | .num_experts_per_tok = 2 | .moe_intermediate_size = 32 | .mova_num_experts = 4 | .mova_num_experts_per_tok = 2' value \
    "its routed layers take their value from value experts (K2-Horizon's v_experts) with no v_proj" \
    "query, key, output"
  passed a_value_of_value_experts_is_refused
}

a_target_the_model_lacks_is_refused
a_feed_forward_target_of_experts_is_refused
a_latent_attention_target_is_refused
a_model_that_trains_no_adapters_is_refused
a_delta_rule_model_is_refused
a_lightning_attention_model_is_refused
a_short_convolution_model_is_refused
a_model_of_per_layer_plans_is_refused
a_shortcut_experts_model_is_refused
a_model_running_its_layers_twice_is_refused
a_hyper_connected_model_is_refused
an_inkling_model_is_refused
a_bottlenecked_query_is_refused
an_attention_target_of_two_head_shapes_is_refused
a_value_of_value_experts_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
