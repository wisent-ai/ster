#!/bin/sh
# Real test of tiled attention (`--attention-query-tile`,
# `--attention-key-tile`, docs/guide/tuning/fine-tuning.md#long-contexts)
# through the built binary: each model is trained twice by the program's `tune sft`,
# once forming every attention's whole score matrix and once in tiles of two
# queries by three keys, and the two runs must report the same losses and
# write the same adapter to TOLERANCE (compare.sh).
#
# The random weights are the models': the four-layer fixture (grouped
# queries, four heads over two key-value heads) read one example at a time
# and as right-padded batches of uneven rows, which the tiles mask per row
# from its length where the whole path builds the batch's mask; the same
# fixture read as Mistral with a three-key sliding window, alone and padded;
# and tiny random checkpoints from the Hub for Gemma 2's softcap with a
# three-key window, GPT-OSS's sinks with a three-key window, and BLOOM's
# ALiBi. A run's first loss is its forward pass before any step; its adapter
# is every gradient after that. Decoding is checked by the program's `generate`: the
# greedy answer read one token at a time against the key-value cache, its
# step attending over the cache's keys in tiles, is the whole path's answer.
#
# Usage: tests/tuning/memory/tiles.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=tiles
. "$(dirname "$0")/../harness.sh"
. "$(dirname "$0")/compare.sh"

# The fixture read as Mistral with a three-key sliding window.
WINDOWED="$ROOT/windowed"
cp -R "$MODEL" "$WINDOWED"
jq '.model_type = "mistral" | .sliding_window = 3' "$MODEL/config.json" >"$WINDOWED/config.json"

tiles_attend_as_the_whole_score_matrix_does() {
  trained whole adapter.safetensors sft "$SFT"
  # shellcheck disable=SC2086
  trained tiled adapter.safetensors sft "$SFT" $TILES
  same_adapters whole tiled
  passed tiles_attend_as_the_whole_score_matrix_does
}

padded_rows_attend_in_tiles_as_whole() {
  trained padded-whole adapter.safetensors sft "$SFT" --batch-size 4
  # shellcheck disable=SC2086
  trained padded-tiled adapter.safetensors sft "$SFT" --batch-size 4 $TILES
  same_adapters padded-whole padded-tiled
  passed padded_rows_attend_in_tiles_as_whole
}

a_sliding_window_attends_in_tiles_as_whole() {
  trained windowed-whole adapter.safetensors sft "$SFT" --model "$WINDOWED"
  # shellcheck disable=SC2086
  trained windowed-tiled adapter.safetensors sft "$SFT" --model "$WINDOWED" $TILES
  same_adapters windowed-whole windowed-tiled
  trained padded-windowed-whole adapter.safetensors sft "$SFT" --model "$WINDOWED" --batch-size 4
  # shellcheck disable=SC2086
  trained padded-windowed-tiled adapter.safetensors sft "$SFT" --model "$WINDOWED" \
    --batch-size 4 $TILES
  same_adapters padded-windowed-whole padded-windowed-tiled
  passed a_sliding_window_attends_in_tiles_as_whole
}

# family NAME REPO PROGRAM TARGETS: REPO from the Hub with its config changed
# by PROGRAM, trained whole and in tiles on the projections TARGETS.
family() {
  hub "$1" "$2" "$3"
  trained "$1-whole" adapter.safetensors sft "$SFT" --model "$ROOT/$1" --targets "$4"
  # shellcheck disable=SC2086
  trained "$1-tiled" adapter.safetensors sft "$SFT" --model "$ROOT/$1" --targets "$4" $TILES
  same_adapters "$1-whole" "$1-tiled"
}

a_softcapped_window_attends_in_tiles_as_whole() {
  family gemma2 hf-internal-testing/tiny-random-Gemma2ForCausalLM '.sliding_window = 3' query,value
  passed a_softcapped_window_attends_in_tiles_as_whole
}

sinks_attend_in_tiles_as_whole() {
  family gpt-oss yujiepan/gpt-oss-tiny-random '.sliding_window = 3' query,value
  passed sinks_attend_in_tiles_as_whole
}

alibi_attends_in_tiles_as_whole() {
  family bloom yujiepan/bloom-tiny-random '.' output
  passed alibi_attends_in_tiles_as_whole
}

# Greedy decoding takes the most likely token at each step, so the two
# answers part only where two logits stand within the runs' rounding of each
# other; on the fixture's prompt no two do.
decoding_in_tiles_answers_as_whole() {
  for model in "$MODEL" "$WINDOWED"; do
    run 0 generate --model "$model" --prompt "describe the sea ." --max-new-tokens 24 \
      --temperature 0 --seed 1 --chat-template off
    whole=$out
    # shellcheck disable=SC2086
    run 0 generate --model "$model" --prompt "describe the sea ." --max-new-tokens 24 \
      --temperature 0 --seed 1 --chat-template off $TILES
    [ -n "$whole" ] || fail "$model answered nothing"
    [ "$out" = "$whole" ] || fail "$model answered '$out' in tiles and '$whole' whole"
  done
  passed decoding_in_tiles_answers_as_whole
}

a_query_tile_without_a_key_tile_is_refused() {
  tune 2 sft "$SFT" --attention-query-tile 2
  # The hole is the argument list the parser lays out on the usage line.
  said "error: the following required arguments were not provided:
  --attention-key-tile <ATTENTION_KEY_TILE>

Usage: $OWN_PROGRAM tune sft " "

For more information, try '--help'."
  passed a_query_tile_without_a_key_tile_is_refused
}

an_attention_tiles_do_not_compute_is_refused() {
  model=yujiepan/deepseek-v4-bf16-tiny-random
  # shellcheck disable=SC2086
  run 1 generate --model "$model" --prompt "the sea" --max-new-tokens 1 \
    --temperature 0 --seed 1 --chat-template off $TILES
  said "Error: attending in tiles (--attention-query-tile 2 --attention-key-tile 3) through $model: $model runs DeepSeek-V4's compressed attention, which takes each query's scores over every key as one matrix the tiles do not compute, so under these flags it would still form that matrix whole; observed: $model: DeepSeek-V4's compressed attention; fix: leave out --attention-query-tile and --attention-key-tile for this model"
  passed an_attention_tiles_do_not_compute_is_refused
}

tiles_attend_as_the_whole_score_matrix_does
padded_rows_attend_in_tiles_as_whole
a_sliding_window_attends_in_tiles_as_whole
a_softcapped_window_attends_in_tiles_as_whole
sinks_attend_in_tiles_as_whole
alibi_attends_in_tiles_as_whole
decoding_in_tiles_answers_as_whole
a_query_tile_without_a_key_tile_is_refused
an_attention_tiles_do_not_compute_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
