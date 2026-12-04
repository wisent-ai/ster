#!/bin/sh
# Real test of loading a T5 checkpoint (`model_type: "t5"`) as an
# encoder-decoder network, through the built binary, on a one-block T5
# written here: d_model 8, two heads of 4, d_ff 16, the four-layer fixture's
# 67-token word-level vocabulary, every weight zero, so every logit is zero
# and only what holds the answer decides it:
#
# - the program's `generate` answers with the decoder: under a pattern the answer is
#   the pattern's one match, and a stop text cuts it as it cuts a causal
#   model's answer;
# - the generation engine, a whole-sequence pass, refuses the checkpoint;
# - a feed-forward the network does not run is refused while the config is
#   read;
# - a prompt past the checkpoint's n_positions, and a whole-sequence run on
#   a checkpoint that states none, are refused.
#
# Usage: tests/models/t5.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=models-t5
. "$(dirname "$0")/../runtime/harness.sh"

# t5_fixture DIR [FEED_FORWARD]: the zero T5 described above at DIR, its
# feed-forward FEED_FORWARD (relu when left out), its tokenizer the
# fixture's.
t5_fixture() {
  dir=$1
  mkdir -p "$dir"
  cp "$MODEL/tokenizer.json" "$dir/"
  jq -n --arg feed "${2:-relu}" '{model_type: "t5", architectures: ["T5ForConditionalGeneration"],
    vocab_size: 67, d_model: 8, num_heads: 2, d_kv: 4, d_ff: 16, num_layers: 1, num_decoder_layers: 1,
    relative_attention_num_buckets: 4, relative_attention_max_distance: 8, feed_forward_proj: $feed,
    tie_word_embeddings: true, decoder_start_token_id: 0, pad_token_id: 0, eos_token_id: 2, n_positions: 64}' >"$dir/config.json"
  jq -cn '
    def attention($at): [["\($at).q.weight", [8, 8]], ["\($at).k.weight", [8, 8]], ["\($at).v.weight", [8, 8]], ["\($at).o.weight", [8, 8]]];
    def dense($at): [["\($at).DenseReluDense.wi.weight", [16, 8]], ["\($at).DenseReluDense.wo.weight", [8, 16]], ["\($at).layer_norm.weight", [8]]];
    [["shared.weight", [67, 8]],
     ["encoder.final_layer_norm.weight", [8]], ["decoder.final_layer_norm.weight", [8]],
     ["encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight", [4, 2]],
     ["decoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight", [4, 2]],
     ["encoder.block.0.layer.0.layer_norm.weight", [8]], ["decoder.block.0.layer.0.layer_norm.weight", [8]],
     ["decoder.block.0.layer.1.layer_norm.weight", [8]]]
    + attention("encoder.block.0.layer.0.SelfAttention") + attention("decoder.block.0.layer.0.SelfAttention")
    + attention("decoder.block.0.layer.1.EncDecAttention")
    + dense("encoder.block.0.layer.1") + dense("decoder.block.0.layer.2")
    | reduce .[] as [$name, $shape] ({at: 0, header: {}};
        (($shape | reduce .[] as $size (1; . * $size)) * 4) as $bytes
        | .header[$name] = {dtype: "F32", shape: $shape, data_offsets: [.at, .at + $bytes]}
        | .at += $bytes)' >"$dir/layout.json"
  head -c "$(jq .at "$dir/layout.json")" /dev/zero >"$dir/data"
  safetensors "$dir/model.safetensors" "$(jq -c .header "$dir/layout.json")" "$dir/data"
  rm "$dir/layout.json" "$dir/data"
}
le64() {
  n=$1
  i=0
  while [ "$i" -lt 8 ]; do
    # shellcheck disable=SC2059
    printf "\\$(printf '%03o' $((n % 256)))"
    n=$((n / 256))
    i=$((i + 1))
  done
}
safetensors() {
  length=$(printf '%s' "$2" | wc -c | tr -d ' ')
  { le64 "$length"; printf '%s' "$2"; cat "$3"; } >"$1"
}

T5="$ROOT/t5"
t5_fixture "$T5"
PROMPT="describe the sea ."

the_decoder_writes_the_answer() {
  run 0 generate --model "$T5" --prompt "$PROMPT" --max-new-tokens 6 --temperature 0 --seed 1 --chat-template off --regex "the sea is calm"
  [ "$out" = "the sea is calm" ] || fail "the T5 decoder held to 'the sea is calm' answered '$out'"
  passed the_decoder_writes_the_answer
}

a_stop_text_cuts_the_decoder_answer() {
  run 0 generate --model "$T5" --prompt "$PROMPT" --max-new-tokens 6 --temperature 0 --seed 1 --chat-template off --regex "the sea is calm" --stop " is"
  [ "$out" = "the sea" ] || fail "the stop text ' is' did not cut the T5 answer to 'the sea': '$out'"
  passed a_stop_text_cuts_the_decoder_answer
}

a_whole_sequence_pass_is_refused() {
  run 1 serve --model "$T5" --listen "[::1]:$((49152 + ($$ + 3571) % 16000))" --batch-rows 1 --kv-block-tokens 4 \
    --kv-blocks 8 --max-new-tokens 2 --temperature 0 --seed 1 --max-body-bytes 4096
  said "Error: running the generation engine ($OWN_PROGRAM serve and tune grpo's rollouts) on the T5 checkpoint: the generation engine ($OWN_PROGRAM serve and tune grpo's rollouts) scores one token sequence from its first position, and a T5 model reads the prompt in its encoder and writes the answer in its decoder, a split that pass does not carry; observed: network: encoder-decoder (T5); fix: run the generation engine ($OWN_PROGRAM serve and tune grpo's rollouts) on a causal-decoder checkpoint"
  passed a_whole_sequence_pass_is_refused
}

a_feed_forward_the_network_does_not_run_is_refused() {
  t5_fixture "$ROOT/tanh" gated-tanh
  run 1 generate --model "$ROOT/tanh" --prompt "$PROMPT" --max-new-tokens 2 --temperature 0 --seed 1
  said "Error: reading the decoder's settings from the checkpoint's config: the config states a variant of a setting (an activation, a norm, a router score, a rotation, a layer kind) that $OWN_NAME's decoder for its family does not implement, so the decoder would compute another model than the weights were trained as; observed: $ROOT/tanh/config.json names feed_forward_proj \"gated-tanh\"; $OWN_NAME runs relu, gelu, gelu_new and silu, each gated (gated-<act>) or not; the config states feed_forward_proj: \"gated-tanh\"; fix: load a checkpoint of a variant $OWN_NAME implements for the family (docs/guide/models/families/decoders.md lists the families $OWN_NAME runs); \`$OWN_PROGRAM support report --description \"…\"\` asks $OWN_NAME's maintainers for this one"
  passed a_feed_forward_the_network_does_not_run_is_refused
}

a_prompt_past_n_positions_is_refused() {
  t5_fixture "$ROOT/short"
  jq '.n_positions = 2' "$ROOT/short/config.json" >"$ROOT/short/config.next" && mv "$ROOT/short/config.next" "$ROOT/short/config.json"
  run 1 generate --model "$ROOT/short" --prompt "$PROMPT" --max-new-tokens 2 --temperature 0 --seed 1 --chat-template off
  said "Error: reading the T5 encoder's sequence: the encoder sequence reaches position 4, past the 2 positions the checkpoint's n_positions says it was trained at; observed: encoder: 4 positions; n_positions: 2; fix: shorten the prompt below 2 tokens, or lower --max-new-tokens"
  passed a_prompt_past_n_positions_is_refused
}

a_checkpoint_without_n_positions_is_refused() {
  t5_fixture "$ROOT/unbounded"
  jq 'del(.n_positions)' "$ROOT/unbounded/config.json" >"$ROOT/unbounded/config.next" && mv "$ROOT/unbounded/config.next" "$ROOT/unbounded/config.json"
  cp docs/examples/tuning/examples.json "$ROOT/examples.json"
  run 1 tune evaluate --model "$ROOT/unbounded" --examples "$ROOT/examples.json" --max-sequence 64 --batch-size 1 --chat-template off
  said "Error: bounding the sequences of the T5 checkpoint: the checkpoint's config.json states no n_positions, so $OWN_NAME has no sequence length to bound its prompts and training rows by; observed: n_positions: absent; fix: add n_positions, the length the checkpoint was trained at, to its config.json"
  passed a_checkpoint_without_n_positions_is_refused
}

the_decoder_writes_the_answer
a_stop_text_cuts_the_decoder_answer
a_whole_sequence_pass_is_refused
a_feed_forward_the_network_does_not_run_is_refused
a_prompt_past_n_positions_is_refused
a_checkpoint_without_n_positions_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
