#!/bin/sh
# Real test of how compiling a tokenizer declaration fails
# (`<program>.tokenizer.declaration`) and how `<program> model tokenizer create`
# writes its output (`<program>.tokenizer.create`), through the built binary.
# Each test writes a copy of docs/examples/model/vocabulary.json through jq
# that is wrong in one way, and checks the whole refusal
# (src/failures/models/tokenizer.rs) and that no output was left behind. The run's
# home is tests/runtime/harness.sh's.
#
# Usage: tests/models/declaration.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=models-declaration . "$(dirname "$0")/../runtime/harness.sh"
EXAMPLE=docs/examples/model/vocabulary.json
# declared NAME JQ: the example declaration through JQ, at $DECLARATION, compiled to
# $ROOT/NAME.out, which must not exist afterwards.
declared() {
  DECLARATION="$ROOT/$1.json"
  jq "$2" "$EXAMPLE" >"$DECLARATION"
  run 1 model tokenizer create --from "$DECLARATION" --output "$ROOT/$1.out"
  [ ! -e "$ROOT/$1.out" ] || fail "a refused declaration left $ROOT/$1.out"
}
# checking SENTENCE: the whole refusal of a declaration that does not check, SENTENCE its
# cause, observed state and fix.
checking() {
  said "Error: checking the tokenizer declaration $DECLARATION: $1"
}

the_example_declaration_compiles() {
  run 0 model tokenizer create --from "$EXAMPLE" --output "$ROOT/ok.out"
  [ "$(echo "$out" | jq .vocabulary_size)" -gt 0 ] || fail "the example declaration compiled to no vocabulary: $out"
  passed the_example_declaration_compiles
}

a_missing_declaration_is_refused() {
  run 1 model tokenizer create --from "$ROOT/absent.json" --output "$ROOT/absent.out"
  said "Error: reading the tokenizer declaration $ROOT/absent.json: no file is there: nothing at $ROOT/absent.json is the declaration --from names; observed: path: $ROOT/absent.json (absent); its directory $ROOT; the system answered: " \
    "; fix: name a tokenizer declaration, as docs/examples/model/vocabulary.json; \`ls -ln $ROOT\` shows what that directory holds"
  passed a_missing_declaration_is_refused
}

a_declaration_without_model_tokens_is_refused() {
  declared none '.modelTokens = []'
  checking "tokenizer declaration $DECLARATION contains no modelTokens, so the model has no identity to read; observed: modelTokens: []; addedTokens: $(jq '.addedTokens | length' "$DECLARATION"); fix: list the model's tokens in order under modelTokens, the unknown token among them"
  passed a_declaration_without_model_tokens_is_refused
}

a_blank_unknown_token_is_refused() {
  declared unknown '.unknownToken = ""'
  checking "tokenizer declaration requires unknownToken: a WordLevel model reads every word it lacks as that token; observed: unknownToken: \"\"; modelTokens: $(jq '.modelTokens | length' "$DECLARATION"); fix: set unknownToken to the content of one of modelTokens, such as \"[UNK]\""
  passed a_blank_unknown_token_is_refused
}

a_blank_verification_text_is_refused() {
  declared blank '.verification.text = "   "'
  checking "tokenizer declaration requires verification.text: the saved tokenizer is proven by encoding and decoding it; observed: verification.text: 3 bytes, all whitespace; fix: set verification.text to a sentence the vocabulary spells, such as one of its own tokens"
  passed a_blank_verification_text_is_refused
}

an_undeclared_unknown_token_is_refused() {
  declared undeclared '.unknownToken = "zzz"'
  checking "tokenizer unknownToken \"zzz\" is absent from its declared modelTokens, so the model has no id to read an unknown word as; observed: unknownToken \"zzz\"; modelTokens: $(jq '.modelTokens | length' "$DECLARATION"), first $(jq '.modelTokens[0].content' "$DECLARATION"); fix: add \"zzz\" to modelTokens, or set unknownToken to one of them"
  passed an_undeclared_unknown_token_is_refused
}

a_blank_model_token_is_refused() {
  declared empty '.modelTokens[5].content = ""'
  checking "tokenizer token at position 5 has empty content, and an empty token is no word to read; observed: modelTokens[5].content: \"\"; the token before it: $(jq '.modelTokens[4].content' "$DECLARATION"); fix: give modelTokens[5] its content, or remove it (every later id moves down by one)"
  passed a_blank_model_token_is_refused
}

a_repeated_model_token_is_refused() {
  declared twice '.modelTokens += [.modelTokens[3]]'
  last=$(jq '.modelTokens | length - 1' "$DECLARATION")
  content=$(jq -r '.modelTokens[3].content' "$DECLARATION")
  checking "tokenizer token \"$content\" at position $last duplicates earlier content; token identities must be unique, since one word has one id; observed: modelTokens[3] and modelTokens[$last] both hold \"$content\"; fix: remove modelTokens[$last] (every later id moves down by one), or give it another content"
  passed a_repeated_model_token_is_refused
}

a_blank_added_token_is_refused() {
  declared added '.addedTokens += [{"content": "", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}]'
  checking "tokenizer declaration $DECLARATION has empty addedTokens content at position 3, and an empty token is no word to read; observed: addedTokens[3].content: \"\"; addedTokens: 4; fix: give addedTokens[3] its content, or remove it"
  passed a_blank_added_token_is_refused
}

a_repeated_added_token_is_refused() {
  declared merged '.addedTokens += [.addedTokens[0]]'
  checking "tokenizer declaration $DECLARATION requested 4 added-token records, but the native operation applied 3 and stored 3 unique identities; addedTokens content must be unique; observed: addedTokens content declared more than once: $(jq '.addedTokens[0].content' "$DECLARATION") at 0 and 3; fix: declare each added token once; one content is one identity"
  passed a_repeated_added_token_is_refused
}

# The verification text, its four words and [CLS] before them, is read back from the
# file the run wrote, which the refusal then removes.
a_post_processor_emitting_an_unmapped_id_is_refused() {
  declared unmapped '.verification.addSpecialTokens = true | .pipeline.postProcessor = {"type": "TemplateProcessing", "single": [{"SpecialToken": {"id": "[CLS]", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}], "pair": [{"Sequence": {"id": "A", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 1}}], "special_tokens": {"[CLS]": {"id": "[CLS]", "ids": [999], "tokens": ["[CLS]"]}}}'
  text=$(jq -r '.verification.text' "$DECLARATION")
  said "Error: running the verification text \"$text\" through the tokenizer saved at $ROOT/unmapped.out: the tokenizer encoded token \"[CLS]\" as id 999, but its vocabulary maps that token to no id: a post-processor emits an id the vocabulary does not hold for it; observed: token 0 of $(($(printf '%s\n' $text | wc -l) + 1)): \"[CLS]\" = 999; the vocabulary: no id; the output $ROOT/unmapped.out this run created was removed; fix: give the post-processor's special tokens the ids the vocabulary holds for them, or add them to addedTokens"
  passed a_post_processor_emitting_an_unmapped_id_is_refused
}

# The path is shown with U+FFFD in place of the byte that is not UTF-8.
an_output_path_that_is_not_utf8_is_refused() {
  run 2 model tokenizer create --from "$EXAMPLE" --output "$ROOT/$(printf 'bad\377').out"
  shown="$ROOT/bad$(printf '\357\277\275').out"
  said "Error: choosing the tokenizer output $shown: the output path is not UTF-8, and the answer names it as JSON text; observed: --output $shown (shown with replacement characters); fix: name the output by a UTF-8 path"
  passed an_output_path_that_is_not_utf8_is_refused
}

an_existing_output_is_not_replaced() {
  echo "kept" >"$ROOT/kept.out"
  run 1 model tokenizer create --from "$EXAMPLE" --output "$ROOT/kept.out"
  said "Error: creating the tokenizer output $ROOT/kept.out: something is already at $ROOT/kept.out, and existing output is not replaced; observed: path: $ROOT/kept.out (a file, 5 bytes, mode " \
    ", owner uid $(id -u)); nothing was written; fix: name a new --output, or remove $ROOT/kept.out first if it is yours to replace"
  [ "$(cat "$ROOT/kept.out")" = "kept" ] || fail "an existing output was changed"
  passed an_existing_output_is_not_replaced
}

the_example_declaration_compiles
a_missing_declaration_is_refused
a_declaration_without_model_tokens_is_refused
a_blank_unknown_token_is_refused
a_blank_verification_text_is_refused
an_undeclared_unknown_token_is_refused
a_blank_model_token_is_refused
a_repeated_model_token_is_refused
a_blank_added_token_is_refused
a_repeated_added_token_is_refused
a_post_processor_emitting_an_unmapped_id_is_refused
an_output_path_that_is_not_utf8_is_refused
an_existing_output_is_not_replaced

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
