#!/bin/sh
# Real test of how turning text into a checkpoint's token ids fails
# (`<program>.runtime.encode`), through the built binary on the four-layer
# fixture `<program> model fixture create` writes.
#
#   * a prompt of only whitespace is refused with exit status 2;
#   * a prompt the tokenizer normalizes away is refused: the copy's
#     tokenizer.json gains a Replace normalizer that deletes "zz";
#   * a conversation is refused on a model without a chat template, while
#     the simulated user carries one;
#   * a decision is refused when the vocabulary has no token for the answer
#     letter, which the fixture's lower-case vocabulary lacks;
#   * a word the tokenizer raises on is refused: the copy's WordLevel
#     model names an unknown token its vocabulary does not hold;
#   * an id past the embedding table is refused before the model reads it:
#     the copy's tokenizer.json spells "zz" as id 67, one past the fixture's
#     67 rows, while words it holds still encode and are answered.
#
# Usage: tests/runtime/encode.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=encode
. "$(dirname "$0")/harness.sh"

a_blank_prompt_is_refused() {
  generate 2 "$MODEL" "   "
  said "Error: encoding the prompt: the prompt is empty or only whitespace, so there is nothing to encode; observed: prompt: \"   \"; fix: give the prompt at least one word"
  passed a_blank_prompt_is_refused
}

text_the_tokenizer_drops_is_refused() {
  cp -R "$MODEL" "$ROOT/normalized"
  jq '.normalizer = {"type": "Replace", "pattern": {"String": "zz"}, "content": ""}' \
    "$MODEL/tokenizer.json" >"$ROOT/normalized/tokenizer.json"
  # Setup: the copy still answers words its tokenizer keeps.
  generate 0 "$ROOT/normalized" "describe the sea ."
  generate 1 "$ROOT/normalized" "zz"
  said "Error: encoding the prompt: this model's tokenizer turns \"zz\" into no tokens, so the model has nothing to read; observed: prompt: \"zz\"; token ids: []; fix: give the prompt text this model's tokenizer keeps, or use the checkpoint's own tokenizer.json if a normalizer added to it removes this text"
  passed text_the_tokenizer_drops_is_refused
}

a_conversation_without_a_chat_template_is_refused() {
  cp -R "$MODEL" "$ROOT/user"
  cp docs/examples/chat-template/tokenizer_config.json "$ROOT/user/tokenizer_config.json"
  cp docs/examples/tuning/grpo-prompts.json "$ROOT/prompts.json"
  run 1 converse --model "$MODEL" --prompts "$ROOT/prompts.json" --user-model "$ROOT/user" \
    --turns 2 --max-new-tokens 2 --max-sequence 64 --temperature 1 --seed 1 --output "$ROOT/conversations.jsonl"
  said "Error: encoding a conversation of several turns: only the model's chat template knows how turns are delimited, and this run's chat template is absent; observed: chat template: absent; it was prompt 0 of $(jq '.prompts | length' "$ROOT/prompts.json"); $ROOT/conversations.jsonl holds at most the 0 conversations played before it; fix: converse with a model whose tokenizer_config.json carries a chat_template, with --chat-template auto"
  passed a_conversation_without_a_chat_template_is_refused
}

# The fixture's vocabulary read as PLaMo's tokenizer.jsonl with no row of
# kind UNKNOWN and no byte rows: a word outside it has no piece to become.
a_text_the_tokenizer_refuses_is_refused() {
  cp -R "$MODEL" "$ROOT/no-unknown"
  rm "$ROOT/no-unknown/tokenizer.json"
  jq -c '.modelTokens | to_entries[] | [.value.content, (0 - .key), "NORMAL"]' \
    "$ROOT/vocabulary.json" >"$ROOT/no-unknown/tokenizer.jsonl"
  generate 1 "$ROOT/no-unknown" "zz"
  said "Error: encoding the prompt: the text holds a piece the tokenizer's vocabulary lacks, and its tokenizer.json names no unknown token (unk_id) to stand in for it; observed: prompt: \"zz\"; the tokenizer holds $(wc -l <"$ROOT/no-unknown/tokenizer.jsonl" | tr -d ' ') tokens; the library answered: Encountered an unknown token but \`unk_id\` is missing; fix: write the prompt with words the vocabulary holds, or use a tokenizer.json whose model names an unk_token"
  passed a_text_the_tokenizer_refuses_is_refused
}

# The fixture's tokenizer.json is a WordLevel model whose unk_token stands
# in for every word it lacks; in the copy it names "[ABSENT]", which the
# vocabulary does not hold, so the model raises on a word outside it, while
# a prompt of words it holds still encodes and is answered.
a_text_the_tokenizer_raises_on_is_refused() {
  cp -R "$MODEL" "$ROOT/no-stand-in"
  jq '.model.unk_token = "[ABSENT]"' "$MODEL/tokenizer.json" >"$ROOT/no-stand-in/tokenizer.json"
  # Setup: the copy still answers words its vocabulary holds.
  generate 0 "$ROOT/no-stand-in" "describe the sea ."
  generate 1 "$ROOT/no-stand-in" "zz"
  said "Error: encoding the prompt: the tokenizers library refused to encode the text: the tokenizer.json's normalizer, pre-tokenizer or model raised on it (a byte its vocabulary cannot represent, a pattern that fails on the text); observed: prompt: \"zz\"; the library answered: WordLevel error: Missing [UNK] token from the vocabulary; fix: use the tokenizer.json the checkpoint was published with, unedited"
  [ -z "$out" ] || fail "a prompt the tokenizer raised on was answered: $out"
  passed a_text_the_tokenizer_raises_on_is_refused
}

a_token_past_the_embedding_table_is_refused() {
  cp -R "$MODEL" "$ROOT/wide"
  jq '.model.vocab.zz = 67' "$MODEL/tokenizer.json" >"$ROOT/wide/tokenizer.json"
  # Setup: the copy still answers words inside the embedding table.
  generate 0 "$ROOT/wide" "describe the sea ."
  generate 1 "$ROOT/wide" "zz"
  said "Error: encoding the prompt: the tokenizer gives \"zz\" the id 67, past the model's embedding table of 67 rows: the tokenizer.json is not the one this checkpoint was trained with; observed: prompt: \"zz\"; \"zz\" at position 0 is id 67; the embedding table holds ids 0 to 66; fix: load the checkpoint with the tokenizer.json it was published with, or one whose ids stay below config.json's vocab_size of 67"
  [ -z "$out" ] || fail "a prompt past the embedding table was answered: $out"
  passed a_token_past_the_embedding_table_is_refused
}

a_label_the_vocabulary_lacks_is_refused() {
  printf '%s' '{"state": "the sea is calm .", "questions": {"mood": {"type": "choice", "instructions": "is the sea calm ?", "criteria": {"calm": "the sea is calm", "storm": "the sea is loud"}}}}' \
    >"$ROOT/decision.json"
  run 1 decide --model "$MODEL" --request "$ROOT/decision.json"
  said "Error: finding the token of answer label \"A\": this tokenizer has no single token for \"A\", so the model's answer cannot be read from one position; observed: spellings looked up: \"A\", \"▁A\", \"ĠA\"; fix: use a model whose vocabulary holds each answer letter as one token; every Llama, Qwen and Mistral vocabulary does"
  passed a_label_the_vocabulary_lacks_is_refused
}

a_blank_prompt_is_refused
text_the_tokenizer_drops_is_refused
a_conversation_without_a_chat_template_is_refused
a_label_the_vocabulary_lacks_is_refused
a_text_the_tokenizer_refuses_is_refused
a_text_the_tokenizer_raises_on_is_refused
a_token_past_the_embedding_table_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
