#!/bin/sh
# Real test of `<program> parity` and how it fails (`<program>.parity`), through the
# built binary on the four-layer fixture (hidden_size 64, 67 tokens). The
# reference states files are the fixture's own model.safetensors: its
# tensors are real safetensors of the shapes each test needs, an up
# projection [128, 64] standing in for 128 positions of states. The run's
# home and fixture are tests/runtime/harness.sh's.
#
# Usage: tests/steering/vectors/parity.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=steering-parity . "$(dirname "$0")/../../runtime/harness.sh"
# parity EXIT RECORDS: <program> parity over a file holding RECORDS (JSON).
parity() {
  echo "{\"records\": $2}" >"$ROOT/parity.json"
  run "$1" parity --model "$ROOT/base" --input "$ROOT/parity.json"
}
ids() { jq -nc "[range($1) | . % 67]"; }
UP=model.layers.0.mlp.up_proj.weight

cp "$ROOT/base/model.safetensors" "$ROOT/states.safetensors"
parity 0 "[{\"tokenIds\": $(ids 128), \"hidden\": \"states.safetensors\", \"tensor\": \"$UP\"}]"
[ "$(echo "$out" | jq '.records[0].positions')" = "128" ] || fail "parity compared other than 128 positions: $out"
passed "128 positions of a [128, 64] reference are compared"

a_missing_parity_file_is_refused() {
  run 1 parity --model "$ROOT/base" --input "$ROOT/absent.json"
  # The hole is the system's words for the missing file.
  said "Error: reading the parity file $ROOT/absent.json: no file is there: nothing at $ROOT/absent.json is the parity file --input names; observed: path: $ROOT/absent.json (absent); its directory $ROOT; the system answered: " \
    "; fix: name the parity file that lists the records to compare; \`ls -ln $ROOT\` shows what that directory holds"
  passed a_missing_parity_file_is_refused
}

a_parity_file_without_records_is_refused() {
  parity 1 "[]"
  # The hole is the file's permission bits.
  said "Error: reading the parity file $ROOT/parity.json: $ROOT/parity.json lists no records to compare, so there is no state to measure; observed: path: $ROOT/parity.json (a file, $(wc -c <"$ROOT/parity.json" | tr -d ' ') bytes, mode " \
    ", owner uid $(id -u)); records: []; fix: list at least one record under \"records\" in $ROOT/parity.json, each naming the token ids (tokenIds) and the states file (hidden)"
  passed a_parity_file_without_records_is_refused
}

a_record_naming_two_id_sources_is_refused() {
  parity 1 '[{"tokenIds": [1, 2], "tokenIdsFile": "ids.json", "hidden": "states.safetensors"}]'
  said "Error: comparing record 0 of the parity file $ROOT/parity.json: record 0 names both tokenIds and tokenIdsFile; give one, so it is clear which ids the reference read; observed: record 0: tokenIds holds 2 ids; tokenIdsFile: ids.json; fix: keep tokenIds or tokenIdsFile in record 0, not both"
  passed a_record_naming_two_id_sources_is_refused
}

a_record_naming_no_ids_is_refused() {
  parity 1 '[{"hidden": "states.safetensors"}]'
  said "Error: comparing record 0 of the parity file $ROOT/parity.json: record 0 names neither tokenIds nor tokenIdsFile, so there are no tokens to read; observed: record 0: hidden states.safetensors; no tokenIds, no tokenIdsFile; fix: give record 0 the token ids the reference read, as tokenIds or as a file named by tokenIdsFile"
  passed a_record_naming_no_ids_is_refused
}

a_missing_token_id_file_is_refused() {
  parity 1 '[{"tokenIdsFile": "absent-ids.json", "hidden": "states.safetensors"}]'
  # The hole is the system's words for the missing file.
  said "Error: reading record 0's token id file $ROOT/absent-ids.json: no file is there: nothing at $ROOT/absent-ids.json is the token id file the record names; tokenIdsFile is read relative to the parity file's directory; observed: path: $ROOT/absent-ids.json (absent); its directory $ROOT; the system answered: " \
    "; fix: name the token id file relative to the parity file's directory; \`ls -ln $ROOT\` shows what it holds"
  passed a_missing_token_id_file_is_refused
}

a_record_without_ids_is_refused() {
  echo '[]' >"$ROOT/ids.json"
  parity 1 '[{"tokenIdsFile": "ids.json", "hidden": "states.safetensors"}]'
  said "Error: comparing record 0 of the parity file $ROOT/parity.json: record 0 holds no token ids, so there is no position to compare; observed: record 0: tokenIdsFile $ROOT/ids.json holds []; fix: give record 0 the token ids the reference read"
  passed a_record_without_ids_is_refused
}

a_token_past_the_vocabulary_is_refused() {
  parity 1 '[{"tokenIds": [1, 2, 999], "hidden": "states.safetensors"}]'
  said "Error: comparing record 0 of the parity file $ROOT/parity.json: record 0 holds token id 999, past the model's 67 tokens: the reference read another tokenizer's ids; observed: record 0: id 999 at position 2; the model's embedding table holds ids 0 to 66; fix: record the reference states with the tokenizer of the model --model names, or compare against the model the ids belong to"
  passed a_token_past_the_vocabulary_is_refused
}

a_missing_states_file_is_refused() {
  parity 1 '[{"tokenIds": [1, 2], "hidden": "absent.safetensors"}]'
  # The hole is the system's words for the missing file.
  said "Error: reading record 0's reference states $ROOT/absent.safetensors: no file is there: nothing at $ROOT/absent.safetensors is the reference states file the record's hidden names; hidden is read relative to the parity file's directory; observed: path: $ROOT/absent.safetensors (absent); its directory $ROOT; the system answered: " \
    "; fix: name the safetensors file the reference wrote, relative to the parity file's directory; \`ls -ln $ROOT\` shows what it holds"
  passed a_missing_states_file_is_refused
}

a_tensor_the_file_lacks_is_refused() {
  parity 1 '[{"tokenIds": [1, 2], "hidden": "states.safetensors", "tensor": "nothing"}]'
  # The holes are the names of the tensors the fixture's checkpoint holds, said twice.
  said "Error: comparing record 0 of the parity file $ROOT/parity.json: $ROOT/states.safetensors holds no tensor \"nothing\"; the record names it, or names none and hidden_states is read; observed: $ROOT/states.safetensors: tensors " \
    "; fix: name the tensor that holds the states with the record's tensor field, one of " ""
  passed a_tensor_the_file_lacks_is_refused
}

a_tensor_of_another_shape_is_refused() {
  parity 1 '[{"tokenIds": [1, 2], "hidden": "states.safetensors", "tensor": "model.norm.weight"}]'
  said "Error: comparing record 0 of the parity file $ROOT/parity.json: $ROOT/states.safetensors's \"model.norm.weight\" is [64]; $OWN_NAME compares [positions, hidden] states, or [1, positions, hidden] of one sequence; observed: $ROOT/states.safetensors: \"model.norm.weight\" of shape [64], F32; fix: save the residual stream of one sequence after the final norm as [positions, hidden]"
  passed a_tensor_of_another_shape_is_refused
}

more_positions_than_tokens_are_refused() {
  parity 1 '[{"tokenIds": [1, 2, 3], "hidden": "states.safetensors", "tensor": "model.embed_tokens.weight"}]'
  said "Error: comparing record 0 of the parity file $ROOT/parity.json: record 0's reference holds 67 positions for 3 tokens: the reference read more tokens than the record lists; observed: $ROOT/states.safetensors: [67, 64]; record 0: 3 token ids; fix: list every token id the reference read in record 0, or save only the positions of those ids"
  passed more_positions_than_tokens_are_refused
}

states_of_another_width_are_refused() {
  parity 1 "[{\"tokenIds\": $(ids 64), \"hidden\": \"states.safetensors\", \"tensor\": \"model.layers.0.mlp.down_proj.weight\"}]"
  said "Error: comparing record 0 of the parity file $ROOT/parity.json: record 0's reference states are 128 wide and this model's 64: they come from a model of another width; observed: $ROOT/states.safetensors: [64, 128]; $ROOT/base: hidden_size 64; fix: compare against states the reference computed for $ROOT/base, or name the model they came from with --model"
  passed states_of_another_width_are_refused
}

# A safetensors file of one F32 tensor of shape [0, 64], written as the
# format is laid out (an eight-byte little-endian header length, the JSON
# header, then the data, here none): a reference that saved no position.
a_tensor_without_positions_is_refused() {
  header='{"empty":{"dtype":"F32","shape":[0,64],"data_offsets":[0,0]}}'
  printf "$(printf '\\%03o' "${#header}")\\000\\000\\000\\000\\000\\000\\000%s" "$header" >"$ROOT/empty.safetensors"
  parity 1 '[{"tokenIds": [1, 2], "hidden": "empty.safetensors", "tensor": "empty"}]'
  said "Error: comparing record 0 of the parity file $ROOT/parity.json: record 0's \"empty\" in $ROOT/empty.safetensors holds no positions to compare; observed: $ROOT/empty.safetensors: \"empty\" of shape [0, 64]; fix: save the states of at least one position"
  [ -z "$out" ] || fail "a record without positions was compared: $out"
  passed a_tensor_without_positions_is_refused
}

a_missing_parity_file_is_refused
a_parity_file_without_records_is_refused
a_record_naming_two_id_sources_is_refused
a_record_naming_no_ids_is_refused
a_missing_token_id_file_is_refused
a_record_without_ids_is_refused
a_token_past_the_vocabulary_is_refused
a_missing_states_file_is_refused
a_tensor_the_file_lacks_is_refused
a_tensor_of_another_shape_is_refused
more_positions_than_tokens_are_refused
states_of_another_width_are_refused
a_tensor_without_positions_is_refused
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
