# Sourced by tests/models/families/tokenizer.sh after its setup, never run
# alone: a split threshold and special and added tokens the library refuses.

# The split pattern built from the threshold and the engine's answer around its own
# message are the engine's (the holes).
a_split_threshold_past_the_engine_is_refused() {
  plamo split '{"break_around_repeated_chars_threshold": 200000}'
  generate 1 "$COPY"
  said "Error: isolating the stretches break_around_repeated_chars_threshold names in $VOCABULARY: the tokenizer config's break_around_repeated_chars_threshold 200000 asks for the split " \
    ", which the regular expression engine the tokenizers library splits with does not compile: a repetition count that large is past its limit; observed: break_around_repeated_chars_threshold: 200000; the engine answered: " \
    "too big number for repeat range" "; fix: set break_around_repeated_chars_threshold in the tokenizer_config.json beside it to the threshold its publisher wrote, or remove the key so no stretch is isolated"
  passed a_split_threshold_past_the_engine_is_refused
}

a_special_token_past_the_reserved_ids_is_refused() {
  glm special '{"tokenizer_class": "ChatGLM4Tokenizer", "added_tokens_decoder": {"999": {"content": "[gMASK]"}}}'
  generate 1 "$COPY"
  said "Error: adding the special tokens of $VOCABULARY: the tokenizer config numbers a special token 999, outside the 1 ids after the vocabulary's 2 ranks; $OWN_NAME adds them in order; observed: added_tokens_decoder: 999; the ids $OWN_NAME adds: 2 to 3 exclusive; fix: $RESTORE"
  passed a_special_token_past_the_reserved_ids_is_refused
}

# Kimi's class reserves 256 ids, and its split pattern is compiled before
# the special tokens are added, so this also shows KIMI_PATTERN compiles.
a_special_token_past_kimi_reserved_ids_is_refused() {
  glm special-kimi '{"tokenizer_class": "TikTokenTokenizer", "added_tokens_decoder": {"999": {"content": "<|im_end|>"}}}'
  generate 1 "$COPY"
  said "Error: adding the special tokens of $VOCABULARY: the tokenizer config numbers a special token 999, outside the 256 ids after the vocabulary's 2 ranks; $OWN_NAME adds them in order; observed: added_tokens_decoder: 999; the ids $OWN_NAME adds: 2 to 258 exclusive; fix: $RESTORE"
  passed a_special_token_past_kimi_reserved_ids_is_refused
}

added_tokens_that_are_not_an_object_are_refused() {
  glm added-list '{"tokenizer_class": "ChatGLM4Tokenizer", "added_tokens_decoder": []}'
  generate 1 "$COPY"
  said "Error: adding the special tokens of $VOCABULARY: the tokenizer config's added_tokens_decoder is not an object of id to token, the form Transformers writes it in; observed: added_tokens_decoder: []; config: $COPY/tokenizer_config.json; fix: $RESTORE"
  passed added_tokens_that_are_not_an_object_are_refused
}

an_added_token_keyed_by_no_id_is_refused() {
  glm added-key '{"tokenizer_class": "ChatGLM4Tokenizer", "added_tokens_decoder": {"x": {"content": "[gMASK]"}}}'
  generate 1 "$COPY"
  said "Error: adding the special tokens of $VOCABULARY: the tokenizer config's added_tokens_decoder keys an entry \"x\", which is not a token id: each key is the id, a whole number, of the token its entry spells; observed: entry \"x\": {\"content\":\"[gMASK]\"}; config: $COPY/tokenizer_config.json; fix: $RESTORE"
  passed an_added_token_keyed_by_no_id_is_refused
}

an_added_token_without_its_content_is_refused() {
  glm added-content '{"tokenizer_class": "ChatGLM4Tokenizer", "added_tokens_decoder": {"2": {"special": true}}}'
  generate 1 "$COPY"
  said "Error: adding the special tokens of $VOCABULARY: entry \"2\" of the tokenizer config's added_tokens_decoder has no \`content\` string, which spells the token the id stands for; observed: entry \"2\": {\"special\":true}; config: $COPY/tokenizer_config.json; fix: $RESTORE"
  passed an_added_token_without_its_content_is_refused
}
