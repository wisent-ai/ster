#!/bin/sh
# Real test of settings a config states that the decoder cannot run, refused
# while the config is read and before a weight is mapped, through the built
# binary: one test per reason (`<program>.model.config.settings-incomplete`,
# `-contradictory`, `-out-of-range` and `-malformed`; `-unimplemented` is
# tests/models/loading/load.sh::a_setting_ster_does_not_implement_is_refused).
#
# Each test copies the four-layer Llama fixture `<program> model fixture create`
# writes, rewrites its config.json into another family's with jq, and asks
# `<program> generate` to load the copy: the refusal comes from the config alone,
# so the fixture's Llama weights are never read.
#
# Every command, its exit status and output go to the run's report.txt.
#
# Usage: tests/models/loading/settings.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=models-settings . "$(dirname "$0")/../../runtime/harness.sh"

# config NAME JQ: a copy of the fixture whose config.json is the fixture's
# through JQ, its path in $COPY.
config() {
  COPY="$ROOT/$1"
  cp -R "$MODEL" "$COPY"
  jq "$2" "$MODEL/config.json" >"$COPY/config.json"
}

# The settings refusals' failed step, causes and fixes (src/failures/model/config.rs);
# each refusal is "Error: $SETTINGS: <cause>; observed: <what the site says>; the config
# states <keys>; fix: <fix>".
SETTINGS="reading the decoder's settings from the checkpoint's config"
INCOMPLETE="the config turns on a part of the decoder (latent attention, a state-space mixer, an expert router, a scaled rotation) and leaves out a setting that part is sized by, and the family gives that setting no default"
INCOMPLETE_FIX="state the settings the observed sentence names, as the checkpoint's publisher does; a config cut short or written by hand leaves them out"
CONTRADICTORY="two settings of the config disagree (a per-layer list of another length than the layers, heads a group count does not divide, widths that do not fit one another), so no decoder can be built that follows both"
CONTRADICTORY_FIX="correct the key the observed sentence names to the value the checkpoint's publisher states: the weights' shapes show which of the two settings is right"
OUT_OF_RANGE="a setting of the config holds a value outside the range the decoder runs (zero where at least one is needed, a width past the head, a layer index past the layers, a scale that is not positive)"
OUT_OF_RANGE_FIX="state the setting within the range the observed sentence names, as the checkpoint's publisher does"
MALFORMED="a setting of the config is not in the form its family spells it (a per-layer mark other than the ones the family names, a list holding something other than numbers, an entry that is not a token id or an object)"
MALFORMED_FIX="state the setting in the form the observed sentence names, as the checkpoint's publisher does"

# DeepSeek-V3.2's latent attention with the parts the test states.
LATENT='.model_type = "deepseek_v32" | .architectures = ["DeepseekV32ForCausalLM"]
  | .kv_lora_rank = 16 | .qk_nope_head_dim = 8 | .qk_rope_head_dim = 8 | .v_head_dim = 16'

an_indexer_without_a_latent_query_is_refused() {
  config no-query-rank "$LATENT | del(.q_lora_rank)"
  generate 1 "$COPY" "describe the sea ."
  said "Error: $SETTINGS: $INCOMPLETE; observed: $COPY/config.json declares DeepSeek Sparse Attention's indexer (index_topk) without latent attention under q_lora_rank; the indexer reads the latent query q_lora_rank sizes; the config states kv_lora_rank: 16, q_lora_rank: absent; fix: $INCOMPLETE_FIX"
  passed an_indexer_without_a_latent_query_is_refused
}

an_indexer_narrower_than_the_rotation_is_refused() {
  config narrow-index "$LATENT | .q_lora_rank = 16 | .index_head_dim = 4"
  generate 1 "$COPY" "describe the sea ."
  said "Error: $SETTINGS: $CONTRADICTORY; observed: $COPY/config.json rotates 8 components of each latent head and the indexer's heads are 4 wide; the indexer rotates as many of its own components; the config states qk_rope_head_dim: 8, index_head_dim: 4; fix: $CONTRADICTORY_FIX"
  passed an_indexer_narrower_than_the_rotation_is_refused
}

# A rotated share three times the head: more components than a head holds.
a_rotation_wider_than_the_head_is_refused() {
  config wide-rotation '.partial_rotary_factor = 3'
  generate 1 "$COPY" "describe the sea ."
  head=$(jq '.head_dim' "$COPY/config.json")
  said "Error: $SETTINGS: $OUT_OF_RANGE; observed: $COPY/config.json rotates $((head * 3)) of $head components per head (partial_rotary_factor, rotary_pct or rotary_dim); the rotated width must be even, above zero and at most the head; the config states head_dim: $head, partial_rotary_factor: 3, rotary_pct: absent, rotary_dim: absent; fix: $OUT_OF_RANGE_FIX"
  passed a_rotation_wider_than_the_head_is_refused
}

# SmolLM3 marks each layer 1 (rotates) or 0 (does not) in no_rope_layers.
a_layer_mark_out_of_form_is_refused() {
  config mark-two '.model_type = "smollm3" | .architectures = ["SmolLM3ForCausalLM"] | .no_rope_layers = [1, 1, 2, 1]'
  generate 1 "$COPY" "describe the sea ."
  said "Error: $SETTINGS: $MALFORMED; observed: $COPY/config.json marks layer 2 in no_rope_layers as 2; expected 0 or 1; the config states no_rope_layers: [1,1,2,1]; fix: $MALFORMED_FIX"
  passed a_layer_mark_out_of_form_is_refused
}

an_indexer_without_a_latent_query_is_refused
an_indexer_narrower_than_the_rotation_is_refused
a_rotation_wider_than_the_head_is_refused
a_layer_mark_out_of_form_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
